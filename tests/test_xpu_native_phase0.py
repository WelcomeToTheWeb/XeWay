"""Validate the host-only XPU-native Phase 0 contract, not model capability.

This suite reads Markdown, the JSON artifact manifests, and the catalog as text. It does not import XeWay, download
artifacts, start a server, or use a GPU. Run: python3 -m unittest -q tests/test_xpu_native_phase0.py
"""
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT / "docs" / "XPU_NATIVE_THROUGHPUT_IMPLEMENTATION.md"
MANIFEST = ROOT / "docs" / "XPU_NATIVE_THROUGHPUT_ARTIFACTS.json"
REFERENCE = ROOT / "docs" / "XPU_NATIVE_REFERENCE_ARTIFACTS.json"
PROCESS = ROOT / "docs" / "MODEL_IMPLEMENTATION.md"

REQUIRED_CAPABILITIES = (
    "Main artifacts and every offered quant",
    "Tokenizer and chat template",
    "Text prefill and decode parity",
    "Streaming, sampling, stop, and errors",
    "Reasoning and thinking controls",
    "Tool calls and tool results",
    "JSON/schema response formats",
    "Conversation cache and save/restore",
    "Native and advertised context",
    "Long-context recall and indexer/recurrent state",
    "Advertised concurrency and slot isolation",
    "Context-x-concurrency corners",
    "MTP/drafter, including per-slot sampled use",
    "Each offered multi-GPU layout",
    "Image input",
    "Video input",
    "Other model modalities",
    "Image generation (separate from vision input)",
    "Catalog, template, CLI/TUI, router, and console",
    "Fresh install, update, rollback, and soak",
    "Documentation and advertised limits",
)


def section(text: str, heading: str) -> str:
    """Return one level-two Markdown section, excluding the next level-two heading."""
    start = text.index(heading) + len(heading)
    rest = text[start:]
    match = re.search(r"\n## ", rest)
    return rest[:match.start()] if match else rest


def matrix_rows(text: str) -> dict[str, dict[str, str]]:
    """Parse the five-column capability table into rows keyed by capability name."""
    rows = {}
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) != 5 or cells[0] == "Capability" or set(cells[0]) == {"-"}:
            continue
        rows[cells[0]] = dict(zip(("capability", "target", "status", "evidence", "owner"), cells))
    return rows


def files_by_path(repository: dict) -> dict[str, dict]:
    return {entry["path"]: entry for entry in repository["files"]}


class Phase0Contract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = CONTRACT.read_text()
        cls.flat = re.sub(r"\s+", " ", cls.text)
        cls.matrix_text = section(cls.text, "## 7. Capability matrix")
        cls.rows = matrix_rows(cls.matrix_text)
        cls.manifest = json.loads(MANIFEST.read_text())
        cls.repositories = {repo["role"]: repo for repo in cls.manifest["repositories"]}
        cls.reference = json.loads(REFERENCE.read_text())

    def test_objective_is_additive_and_future_work_requires_authorization(self):
        for phrase in (
            "side-by-side XPU-native model/artifact path",
            "higher Intel Arc throughput at quality parity",
            "preserving every current GGUF model and runtime path",
            "This contract does not authorize a future GPU window, weight download, training run, engine build, or Hy4.1-Flash edit",
            "The separate Hy4.1-Flash worktree is explicitly out of scope",
            "A document validator can check this contract, but it is not evidence that a model runs",
        ):
            self.assertIn(phrase, self.flat)

    def test_production_restore_command_and_trap_are_exact(self):
        executable = (ROOT / "xeway").name
        self.assertIn("`EXIT` trap", self.text)
        self.assertIn("systemd-run --user --scope", self.text)
        self.assertIn(f"`python3 {executable} status`", self.text)
        self.assertNotIn("xeyway", self.text)

    def test_candidate_identities_and_immutable_revisions(self):
        for phrase in (
            "`qwen4-35b-unsloth`",
            "`unsloth/Qwen4-35B-A3B-GGUF`",
            "`3260a77d6f04ad2a5b227b1915b6a1d148140fad`",
            "`qwen4-35b-xpu-fp8`",
            "`Qwen/Qwen4-35B-A3B-FP8`",
            "`96ea0a8503cae69ab63ba4710bce595e50d2998e`",
            "`Qwen/Qwen4-35B-A3B`",
            "`c93e56b88723044caa5fb44d752795e41f7a0cc8`",
            "Contract placeholder only; not added to `xeway` or advertised",
        ):
            self.assertIn(phrase, self.flat)
        self.assertNotIn("qwen4-35b-xpu-fp8", (ROOT / "xeway").read_text())

    def test_baseline_artifact_pins_are_recorded(self):
        for phrase in (
            "24,719,106,144",
            "df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6",
            "11,520,258,240",
            "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
            "3,763,559,936",
            "4e5f55ce1e550633125d821aa82f55a7f1223d7d19c57ad887f5ab453806a899",
            "899,283,200",
            "3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6",
            "902,822,144",
            "db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e",
            "1,786,304,768",
            "15a5c0d161a770948e7abfc0388d77f9af93bb7b66b9507bbdc7fed592befd4a",
            "36,239,364,384",
        ):
            self.assertIn(phrase, self.flat)

    def test_native_artifact_pins_and_provenance_are_distinguished(self):
        for phrase in (
            "60,165,780,266",
            "33 safetensors shards",
            "All 33 LFS SHA-256 pins are recorded",
            "56 native entries: 55",
            "35 LFS files",
            "1,920,045,114",
            "590b39795890b183ec2611a98426cb940769ab4ed0ec99d37c1483dc93250554",
            "1,775,814,456",
            "59865f32c67e822cb00fec3e8ba42fc2c5e151618d2d912c725619882c13ff58",
            "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e",
            "8dde380a6405e935f5de16a99eb61c824f3f814dd1ed298784c72babb7a03cdd",
            "4e1fa250a8d8620c7883d28f880c31abb3eec2e6",
            "7ee2e3fb7c53edae755b8602eacdd29c92c2c283",
            "An LFS OID can serve as the SHA-256 pin",
            "A regular Hugging Face git OID is provenance",
            "not** a SHA-256 content pin",
            "docs/XPU_NATIVE_THROUGHPUT_ARTIFACTS.json",
        ):
            self.assertIn(phrase, self.flat)

    def test_manifest_inventory_is_complete_and_native_shards_are_pinned(self):
        native = self.repositories["native_candidate"]
        self.assertEqual(native["repository"], "Qwen/Qwen4-35B-A3B-FP8")
        self.assertEqual(native["revision"], "96ea0a8503cae69ab63ba4710bce595e50d2998e")
        self.assertEqual(native["tree"], {"pages": 2, "entries": 56, "files": 55, "directories": 1, "lfs_files": 35})
        files = native["files"]
        self.assertEqual(len(files), 55)
        self.assertEqual(len(files_by_path(native)), 55)
        shards = [entry for entry in files if entry["role"] == "main_shard"]
        self.assertEqual(len(shards), 33)
        self.assertEqual(sum(entry["bytes"] for entry in shards), 60165780266)
        self.assertEqual({entry["path"] for entry in shards},
                         {f"model-{number:05d}-of-00033.safetensors" for number in range(1, 34)})
        for shard in shards:
            with self.subTest(shard=shard["path"]):
                self.assertRegex(shard["sha256"], r"^[0-9a-f]{64}$")
                self.assertEqual(shard["provenance"]["kind"], "lfs")
                self.assertEqual(shard["sha256"], shard["provenance"]["lfs_oid"])
                self.assertEqual(shard["phase0_use"], "arm-b candidate inventory")
                self.assertTrue(shard["owner"])
        by_path = files_by_path(native)
        self.assertEqual(by_path["model-00001-of-00033.safetensors"]["sha256"],
                         "590b39795890b183ec2611a98426cb940769ab4ed0ec99d37c1483dc93250554")
        self.assertEqual(by_path["model-00033-of-00033.safetensors"]["sha256"],
                         "59865f32c67e822cb00fec3e8ba42fc2c5e151618d2d912c725619882c13ff58")

    def test_manifest_native_regular_files_have_verified_content_hashes(self):
        native = self.repositories["native_candidate"]
        regular = [entry for entry in native["files"] if entry["provenance"]["kind"] == "git"]
        lfs = [entry for entry in native["files"] if entry["provenance"]["kind"] == "lfs"]
        self.assertEqual(len(regular), 20)
        self.assertEqual(len(lfs), 35)
        self.assertEqual(sum(entry["bytes"] for entry in regular), 18128264)
        for entry in regular:
            with self.subTest(path=entry["path"]):
                self.assertRegex(entry["sha256"], r"^[0-9a-f]{64}$")
                self.assertIsNone(entry["provenance"]["lfs_oid"])
                self.assertRegex(entry["provenance"]["git_oid"], r"^[0-9a-f]{40}$")
        for entry in lfs:
            with self.subTest(path=entry["path"]):
                self.assertRegex(entry["sha256"], r"^[0-9a-f]{64}$")
                self.assertEqual(entry["sha256"], entry["provenance"]["lfs_oid"])
        expected = {
            "date": "2026-12-25",
            "method": "HTTPS content streams; SHA-256 and git blob SHA-1 computed in memory",
            "files": 20,
            "bytes": 18128264,
            "all_sizes_match": True,
            "all_git_oids_match": True,
        }
        self.assertEqual(native["content_verification"], expected)
        self.assertEqual(self.manifest["content_verification"]["native_candidate"], expected)
        self.assertIn(
            "Regular-file content SHA-256 and all 33 main-shard LFS size/SHA-256 pins verified 2026-12-25",
            native["contract_defaults"]["integrity_test"],
        )
        for phrase in (
            "native regular files and all 33 native main-shard LFS pins verified on fetch",
            "runtime UNKNOWN",
            "9 GGUF regular-file hashes and every other LFS on-fetch verification pending",
            "native FP8 weights downloaded for the approved load attempt",
            "no base weights downloaded",
        ):
            self.assertIn(phrase, self.manifest["status"])

    def test_native_main_shards_are_fetch_verified_without_runtime_qualification(self):
        expected = {
            "status": "verified",
            "date": "2026-12-25",
            "method": "Authorized eight-worker HTTPS fetch; size and SHA-256 computed in one pass per stream",
            "files": 33,
            "bytes": 60165780266,
            "all_sizes_match": True,
            "all_sha256_match": True,
            "finished_at": "2026-12-25T06:09:59.083914+00:00",
            "receipt": "/home/webadmin/model-staging/Qwen4-35B-A3B-FP8-96ea0a85/FETCH_OK.json",
            "receipt_manifest_sha256": "c67380daf811ee583e55076c019c39c226221f6e1b36bfee0e4198bc5a87d79b",
            "scope": (
                "Exactly the 33 pinned main_shard LFS files; tokenizer.json, tiktoken.model, and every other "
                "non-main_shard LFS artifact were excluded"
            ),
        }
        self.assertEqual(self.manifest["content_verification"]["native_main_shards"], expected)
        self.assertEqual(self.repositories["native_candidate"]["lfs_main_shard_verification"], expected)
        self.assertIn("Fetch verification proves artifact integrity only", self.manifest["notes"][4])
        self.assertIn("does not qualify runtime support, forward correctness, parity, or throughput", self.manifest["notes"][4])

    def test_manifest_baseline_regular_files_remain_pending(self):
        baseline = self.repositories["gguf_baseline"]
        regular = [entry for entry in baseline["files"] if entry["provenance"]["kind"] == "git"]
        lfs = [entry for entry in baseline["files"] if entry["provenance"]["kind"] == "lfs"]
        self.assertEqual(len(regular), 9)
        self.assertEqual(len(lfs), 62)
        for entry in regular:
            with self.subTest(path=entry["path"]):
                self.assertIsNone(entry["sha256"])
                self.assertIsNone(entry["provenance"]["lfs_oid"])
                self.assertRegex(entry["provenance"]["git_oid"], r"^[0-9a-f]{40}$")
        for entry in lfs:
            self.assertRegex(entry["sha256"], r"^[0-9a-f]{64}$")
            self.assertEqual(entry["sha256"], entry["provenance"]["lfs_oid"])
        self.assertEqual(baseline["content_verification"], {
            "status": "pending",
            "regular_files": 9,
            "null_hashes": 9,
            "reason": "Not fetched in the 2026-12-25 native/base small-file verification pass",
        })
        self.assertEqual(
            self.manifest["content_verification"]["gguf_baseline"], baseline["content_verification"]
        )
        self.assertIn("regular files require content hashing first", baseline["contract_defaults"]["integrity_test"])

    def test_manifest_baseline_mmproj_pins_and_arm_a_selection(self):
        baseline = self.repositories["gguf_baseline"]
        self.assertEqual(baseline["revision"], "3260a77d6f04ad2a5b227b1915b6a1d148140fad")
        self.assertEqual(baseline["tree"], {"pages": 2, "entries": 96, "files": 71, "directories": 25, "lfs_files": 62})
        files = files_by_path(baseline)
        expected = {
            "mmproj-F16.gguf": (899283200, "3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6"),
            "mmproj-BF16.gguf": (902822144, "db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e"),
            "mmproj-F32.gguf": (1786304768, "15a5c0d161a770948e7abfc0388d77f9af93bb7b66b9507bbdc7fed592befd4a"),
        }
        for path, (size, sha256) in expected.items():
            with self.subTest(path=path):
                self.assertEqual(files[path]["bytes"], size)
                self.assertEqual(files[path]["sha256"], sha256)
                self.assertEqual(files[path]["role"], "vision_encoder")
        core = {
            "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf":
                (24719106144, "df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6", "main_shard"),
            "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf":
                (11520258240, "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4", "main_shard"),
            "MTP/mtp-Qwen4-35B-A3B-BF16.gguf":
                (3763559936, "4e5f55ce1e550633125d821aa82f55a7f1223d7d19c57ad887f5ab453806a899", "mtp_drafter"),
        }
        for path, (size, sha256, role) in core.items():
            with self.subTest(path=path):
                self.assertEqual(files[path]["bytes"], size)
                self.assertEqual(files[path]["sha256"], sha256)
                self.assertEqual(files[path]["role"], role)
        self.assertEqual(files["mmproj-F16.gguf"]["phase0_use"], "arm-a selected")
        self.assertEqual(files["mmproj-BF16.gguf"]["phase0_use"], "baseline inventory only")
        self.assertEqual(files["mmproj-F32.gguf"]["phase0_use"], "baseline inventory only")
        selected = {entry["path"] for entry in baseline["files"] if entry["phase0_use"] == "arm-a selected"}
        self.assertEqual(selected, {
            "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
            "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
            "MTP/mtp-Qwen4-35B-A3B-BF16.gguf",
            "mmproj-F16.gguf",
        })

    def test_reference_base_inventory_and_content_hashes_are_complete(self):
        base = self.reference["base_model"]
        self.assertEqual(self.reference["schema"], "xeway.xpu-native-reference-artifacts.v1")
        self.assertEqual(base["repository"], "Qwen/Qwen4-35B-A3B")
        self.assertEqual(base["revision"], "c93e56b88723044caa5fb44d752795e41f7a0cc8")
        self.assertEqual(base["role"], "reference_base")
        self.assertEqual(base["declared_transformers_version"], "5.26.0.dev0")
        self.assertEqual(base["created_at"], "2026-12-03T02:45:46.000Z")
        self.assertEqual(base["last_modified"], "2026-12-08T06:25:25.000Z")
        self.assertEqual(base["tree"], {
            "pages": 2,
            "entries": 56,
            "files": 55,
            "directories": 1,
            "lfs_files": 35,
            "safetensors_files": 33,
            "safetensors_bytes": 113646722552,
        })
        self.assertEqual(len(base["files"]), 55)
        self.assertEqual(len(files_by_path(base)), 55)
        shards = [entry for entry in base["files"] if entry["role"] == "main_shard"]
        self.assertEqual(len(shards), 33)
        self.assertEqual(sum(entry["bytes"] for entry in shards), 113646722552)
        regular = [entry for entry in base["files"] if entry["provenance"]["kind"] == "git"]
        lfs = [entry for entry in base["files"] if entry["provenance"]["kind"] == "lfs"]
        self.assertEqual(len(regular), 20)
        self.assertEqual(len(lfs), 35)
        self.assertEqual(sum(entry["bytes"] for entry in regular), 10878886)
        for entry in regular:
            with self.subTest(path=entry["path"]):
                self.assertRegex(entry["sha256"], r"^[0-9a-f]{64}$")
                self.assertRegex(entry["provenance"]["git_oid"], r"^[0-9a-f]{40}$")
                self.assertIsNone(entry["provenance"]["lfs_oid"])
        for entry in lfs:
            with self.subTest(path=entry["path"]):
                self.assertRegex(entry["sha256"], r"^[0-9a-f]{64}$")
                self.assertEqual(entry["sha256"], entry["provenance"]["lfs_oid"])
        self.assertEqual(base["content_verification"], {
            "date": "2026-12-25",
            "method": "HTTPS content streams; SHA-256 and git blob SHA-1 computed in memory",
            "files": 20,
            "bytes": 10878886,
            "all_sizes_match": True,
            "all_git_oids_match": True,
        })
        self.assertIn("Regular-file content SHA-256 verified 2026-12-25", base["contract_defaults"]["integrity_test"])

    def test_reference_source_commit_version_hashes_and_scope_are_pinned(self):
        source = self.reference["reference_source"]
        self.assertEqual(source["repository"], "huggingface/transformers")
        self.assertEqual(source["revision"], "71365fe15f003d4a0b405d9b2587bc7b6934e279")
        self.assertEqual(source["role"], "reference_source")
        self.assertEqual(source["commit_date"], "2026-12-08T06:03:51Z")
        self.assertEqual(source["version"], "5.28.0.dev0")
        self.assertEqual(source["inventory_scope"], "Selected oracle source files, not a full dependency or environment lock")
        self.assertEqual(
            source["version_relationship"],
            "Checkpoint config declares 5.26.0.dev0; candidate source reports 5.28.0.dev0; compatibility is UNKNOWN: "
            "the native load reached forward but was kernel-blocked, and no successful forward or parity evidence exists",
        )
        self.assertEqual(len(source["files"]), 24)
        self.assertEqual(len(files_by_path(source)), 24)
        self.assertEqual(sum(entry["bytes"] for entry in source["files"]), 1746116)
        for entry in source["files"]:
            with self.subTest(path=entry["path"]):
                self.assertEqual(entry["provenance"]["kind"], "git")
                self.assertRegex(entry["sha256"], r"^[0-9a-f]{64}$")
                self.assertRegex(entry["provenance"]["git_oid"], r"^[0-9a-f]{40}$")
                self.assertIsNone(entry["provenance"]["lfs_oid"])
        self.assertEqual(source["content_verification"], {
            "date": "2026-12-25",
            "method": "HTTPS content streams; SHA-256 and git blob SHA-1 computed in memory",
            "files": 24,
            "bytes": 1746116,
            "all_sizes_match": True,
            "all_git_oids_match": True,
        })
        self.assertIn("Regular-file content SHA-256 verified 2026-12-25", source["contract_defaults"]["integrity_test"])
        files = files_by_path(source)
        expected_hashes = {
            "src/transformers/models/qwen4_moe/modeling_qwen4_moe.py":
                "6e0bac4c340c90ece8ecfceb5e7ce461266c76c5ea762546377bbf83dee0d9ce",
            "src/transformers/generation/candidate_generator.py":
                "efe130ac89c22825236f5e8225cde751ca884385e970aca80a6fbb0fa6b71bfd",
            "src/transformers/conversion_mapping.py":
                "603b9847d2e582bfed8c445a1b24f9b122f79c02c13b98984fe42224cca74a4c",
            "src/transformers/quantizers/quantizer_finegrained_fp8.py":
                "f4519d56dbfc6f75d081570bbb1bd5043bae7232075bfd2446ae6107cff503f2",
        }
        for path, sha256 in expected_hashes.items():
            self.assertEqual(files[path]["sha256"], sha256)
        self.assertTrue({
            "src/transformers/configuration_utils.py",
            "src/transformers/cache_utils.py",
            "src/transformers/generation/utils.py",
            "src/transformers/quantizers/auto.py",
            "src/transformers/quantizers/base.py",
        }.issubset(files))
        current = source["current_main"]
        self.assertEqual(current["commit"], "f49b28caecaa62d8ada68f639d06aad8b2aea7b6")
        self.assertEqual(current["version"], "5.28.0.dev0")
        self.assertEqual(
            current["modeling_sha256"],
            "9ff17dd92320b081b148e2352faa71d75ced1ae7f091bd5929bbba84869bc947",
        )
        self.assertFalse(current["substituted"])
        self.assertNotEqual(current["modeling_sha256"], files["src/transformers/models/qwen4_moe/modeling_qwen4_moe.py"]["sha256"])

    def test_reference_index_comparison_is_exact_and_still_not_a_load_test(self):
        comparison = self.reference["index_comparison"]
        self.assertEqual(
            comparison["method"],
            "model.safetensors.index.json weight_map key sets; metadata only, no weight tensors read",
        )
        self.assertEqual(comparison["base"], {
            "total_keys": 1466,
            "packed_expert_tensors": 82,
            "per_expert_weight_and_scale_keys": 0,
            "per_expert_weight_keys": 0,
            "per_expert_scale_keys": 0,
            "mtp_keys": 31,
            "ple_shard_keys": 128,
            "ple_scale_keys": [],
            "vision_keys": 333,
        })
        self.assertEqual(comparison["native"], {
            "total_keys": 64361,
            "packed_expert_tensors": 0,
            "per_expert_weight_and_scale_keys": 62976,
            "per_expert_weight_keys": 31488,
            "per_expert_scale_keys": 31488,
            "mtp_keys": 1565,
            "ple_shard_keys": 128,
            "ple_scale_keys": [
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale"
            ],
            "vision_keys": 333,
        })
        self.assertEqual(comparison["comparison"], {
            "shared_keys": 1384,
            "base_only_keys": 82,
            "native_only_keys": 62977,
            "shared_mtp_keys": 29,
            "base_only_mtp_keys": 2,
            "native_only_mtp_keys": 1536,
        })
        self.assertEqual(comparison["load_status"], "UNKNOWN")
        self.assertEqual(
            {(entry["path"], entry["lines"]) for entry in comparison["reference_mapping_evidence"]},
            {
                ("src/transformers/conversion_mapping.py", "1540-1553"),
                ("src/transformers/conversion_mapping.py", "2626-2669"),
                ("src/transformers/quantizers/base.py", "316-370"),
                ("src/transformers/configuration_utils.py", "1602-1648"),
            },
        )

    def test_reference_oracle_load_attempt_is_kernel_blocked_and_constraints_are_explicit(self):
        oracle = self.reference["oracle"]
        self.assertEqual(oracle["status"], "UNKNOWN")
        self.assertTrue(oracle["weights_downloaded"])
        self.assertFalse(oracle["base_weights_downloaded"])
        self.assertIn("Native FP8 only: 33 main shards plus 20 regular files", oracle["weight_download_scope"])
        self.assertTrue(oracle["small_regular_files_fetched"])
        self.assertTrue(oracle["reference_load_run"])
        self.assertIn("base model was not downloaded or loaded", oracle["reference_load_scope"])
        self.assertEqual(oracle["reference_load_status"], "MODEL_LOADED; FORWARD_SMOKE_ERROR")
        self.assertTrue(oracle["forward_smoke_run"])
        self.assertIn("kernels-community/finegrained-fp8", oracle["forward_smoke_status"])
        self.assertEqual(oracle["numerical_tolerances"], "UNKNOWN")
        self.assertEqual(oracle["tokenizer"], {
            "repository": "Qwen/Qwen4-35B-A3B",
            "revision": "c93e56b88723044caa5fb44d752795e41f7a0cc8",
            "trust_remote_code": True,
            "applies_to": ["AutoTokenizer", "AutoProcessor"],
            "compat_jinja_token_ids_may_differ": True,
            "required_evidence": (
                "Reference token-ID and formatted-text goldens; evaluate the compatibility Jinja path separately"
            ),
        })
        memory = oracle["memory"]
        ple = memory["ple_embedding"]
        self.assertEqual(ple["padded_vocab_size"], 160003584)
        self.assertEqual(ple["heads"], 16)
        self.assertEqual(ple["head_width"], 128)
        self.assertEqual(ple["parameters"], 20480458752)
        self.assertEqual(ple["native_fp8_weight_bytes"], 20480458752)
        self.assertEqual(ple["native_fp8_weight_gib"], 19.07391357421875)
        self.assertEqual(ple["base_bf16_weight_bytes"], 40960917504)
        self.assertEqual(ple["base_bf16_weight_gib"], 38.1478271484375)
        self.assertEqual(ple["supersedes_approx_gib"], 95)
        self.assertIn("config/source-derived", ple["status"])
        self.assertIn("excludes scales, projections", ple["scope"])
        self.assertEqual(memory["index_total_size_bytes"], {
            "native_fp8": 60156564986,
            "base": 113646523896,
        })
        self.assertIn("not usable for Qwen4 PLE/MTP", memory["fit_calculator_status"])
        self.assertEqual(memory["base_safetensors_gib"], 105.84)
        self.assertEqual(memory["native_fp8_safetensors_gib"], 56.03)
        self.assertEqual(memory["local_ram_gib"], 91.7)
        self.assertIn("Concatenate(force_cpu=True)", memory["reference_handling"])
        self.assertIn("_no_placement_params", memory["reference_handling"])
        self.assertIn("offload or different-hardware plan is required", memory["constraint"])
        self.assertEqual(oracle["required_before_parity"], [
            "Explicit authorization for base weights, any required kernel artifacts, and further compute",
            "Resolve checkpoint 5.26.0.dev0 versus source 5.28.0.dev0 compatibility and assign a named reference/QA owner",
            "Base and native FP8 reference loads with complete tensor-mapping reports and successful forward execution",
            "Repeated reference outputs and pre-registered logits, KL, and greedy tolerances",
            "Reference tokenizer/processor goldens and MTP draft/rollback evidence",
        ])
        self.assertEqual(
            self.reference["status"],
            "native regular files and 33 main shards verified; pinned native load reached forward but was kernel-blocked; "
            "base weights, successful forward, numerical parity, runtime capability, and throughput UNKNOWN",
        )

    def test_gpu_window_records_attempts_device_map_environment_and_restore(self):
        window = self.reference["gpu_window"]
        self.assertIn("Native FP8 only", window["authorization"])
        self.assertEqual(window["environment_lock"]["image_digest"], (
            "vllm/vllm-openai-xpu@sha256:"
            "2bc19772cd5db314baa35f49767cba2feb484bda3ce8920614e99ea0f4f93e03"
        ))
        self.assertEqual(window["environment_lock"]["source_commit"], "71365fe15f003d4a0b405d9b2587bc7b6934e279")
        self.assertFalse(window["environment_lock"]["package_installation_performed"])
        self.assertEqual(len(window["attempts"]), 2)
        first, second = window["attempts"]
        self.assertEqual(first["result"], "ERROR_BEFORE_FORWARD")
        self.assertIn("kernels-community/activation", first["error"])
        self.assertTrue(first["production_restored"])
        self.assertEqual(second["result"], "MODEL_LOADED_FORWARD_ERROR")
        self.assertEqual(second["weight_groups_loaded"], 1389)
        self.assertEqual(second["weight_groups_total"], 1389)
        self.assertIn("kernels-community/finegrained-fp8", second["error"])
        self.assertEqual(second["device_map"], {"0": 4, "1": 29, "cpu": 42})
        self.assertTrue(second["production_restored"])
        self.assertFalse(second["parity_claim"])
        self.assertFalse(second["throughput_claim"])
        self.assertIn("Most modules mapped to CPU", second["limitation"])
        self.assertIn("overwrote the richer pre-forward LOADED result with failure-only JSON", second["limitation"])
        self.assertEqual(window["production_restoration"], {
            "config": "xeway-nemochonk-unbound-mxfp4-moe",
            "status": "ready",
            "port": 33123,
            "in_flight": 0,
            "evidence": "python3 /home/webadmin/XeWay/xeway status after both attempts and again during evidence closeout",
        })
        self.assertIn("Base weights", window["remaining_authorization"])
        self.assertIn("kernels-community/finegrained-fp8 v4", window["remaining_authorization"])

    def test_contract_records_reference_source_and_index_layout_evidence(self):
        for phrase in (
            "71365fe15f003d4a0b405d9b2587bc7b6934e279",
            "f49b28caecaa62d8ada68f639d06aad8b2aea7b6",
            "6e0bac4c340c90ece8ecfceb5e7ce461266c76c5ea762546377bbf83dee0d9ce",
            "9ff17dd92320b081b148e2352faa71d75ced1ae7f091bd5929bbba84869bc947",
            "MTPCandidateGenerator",
            "MtpModel",
            "MtpCache",
            "use_mtp",
            "1,466 keys",
            "64,361 keys",
            "62,976 per-expert weight-and-scale keys",
            "1,384 keys and 29 MTP keys",
            "82 base-only keys",
            "62,977 native-only keys",
            "conversion_mapping.py:1540-1553",
            "conversion_mapping.py:2626-2669",
            "quantizers/base.py:316-370",
            "docs/XPU_NATIVE_REFERENCE_ARTIFACTS.json",
            "selected source set, not by itself a full dependency lock",
            "image/environment lock is recorded under `gpu_window`",
        ):
            self.assertIn(phrase, self.flat)

    def test_contract_records_fetch_load_forward_blocker_and_restore(self):
        for phrase in (
            "Phase 0, evidence collection. Native load was attempted",
            "All 33 size/content SHA-256 pins verified on fetch 2026-12-25",
            "`FETCH_OK.json`: 53 files (33 main shards + 20 regular files), 60,183,908,530 total bytes",
            "All 1,389 weight groups loaded and forward began",
            "`kernels-community/finegrained-fp8` v4 was not cached offline",
            "Device map: 4 modules on device 0, 29 on device 1, 42 on CPU",
            "Production restored ready on port 33123 with zero in flight",
            "no numerical outputs, parity, or throughput evidence",
            "Base weights, further oracle compute, and parity runs have not been authorized or run",
        ):
            self.assertIn(phrase, self.flat)

    def test_contract_records_tokenizer_and_ple_memory_constraints(self):
        for phrase in (
            "trust_remote_code=True",
            "tokenization_qwen4.Qwen4Tokenizer",
            "processing_qwen4.Qwen4VLProcessor",
            "different token IDs",
            "160,003,584 with 16 heads of width 128",
            "20,480,458,752 embedding parameters",
            "19.07 GiB at one byte/parameter",
            "38.15 GiB at two bytes/parameter",
            "supersedes the earlier approximately 95 GiB estimate",
            "does not model Qwen4's PLE/MTP layout",
            "60,156,564,986 native and 113,646,523,896 base bytes",
            "128 PLE shards",
            "Concatenate(..., force_cpu=True)",
            "_no_placement_params",
            "113,646,722,552 bytes (105.84 GiB)",
            "91.7 GiB RAM",
            "60,165,780,266 bytes (56.03 GiB)",
            "offload or different-hardware plan",
            "local test constraints, not product limits",
        ):
            self.assertIn(phrase, self.flat)

    def test_manifest_defaults_cover_lifecycle_and_every_file_has_an_owner(self):
        for repository in self.repositories.values():
            with self.subTest(repository=repository["repository"]):
                defaults = repository["contract_defaults"]
                for field in ("required_or_optional", "fetch_test", "integrity_test", "update_test",
                              "reinstall_test", "evidence_path"):
                    self.assertIn(field, defaults)
                self.assertEqual(defaults["required_or_optional"], "TBD")
                self.assertIn("not run", defaults["fetch_test"])
                self.assertIn("UNKNOWN", defaults["evidence_path"])
                for entry in repository["files"]:
                    for field in ("path", "role", "bytes", "sha256", "provenance", "phase0_use", "owner"):
                        self.assertIn(field, entry)
                    self.assertIsInstance(entry["bytes"], int)
                    self.assertTrue(entry["owner"])

    def test_native_config_facts_do_not_become_runtime_claims(self):
        for phrase in (
            "Qwen4MoeForConditionalGeneration",
            "model_type: qwen4_moe",
            "quant_method: fp8",
            "weight block size `[128, 128]`",
            ".text_config.max_position_embeddings = 1048576",
            "40 hidden layers; 256 experts; 8 experts per token",
            ".vision_config.model_type = qwen4_moe_vision",
            ".text_config.mtp.num_hidden_layers = 1",
            ".text_config.mtp_num_hidden_layers = 1",
            "do not prove that XeWay can load or serve the native MTP tensors",
        ):
            self.assertIn(phrase, self.flat)

    def test_manifest_schema_covers_integrity_and_lifecycle(self):
        manifest = section(self.text, "### 4.4 Required manifest schema")
        for field in (
            "repository", "revision", "tree", "contract_defaults", "path", "role", "bytes", "sha256",
            "provenance", "phase0_use", "required_or_optional", "fetch_test", "integrity_test", "update_test",
            "reinstall_test", "owner", "evidence_path",
        ):
            self.assertIn(f"`{field}`", manifest)
        for auxiliary in ("mmproj", "MTP/drafter", "indexer/PLE/table", "sidecars", "license", "reference code"):
            self.assertIn(auxiliary, manifest)
        self.assertIn("docs/XPU_NATIVE_REFERENCE_ARTIFACTS.json", manifest)
        self.assertIn("selected source", manifest)
        self.assertIn("not by itself a full dependency lock", manifest)
        self.assertIn("image/environment lock is recorded under", manifest)
        self.assertIn("successful base/native FP8 forward loads", manifest)
        self.assertIn("pre-registered tolerances", manifest)

    def test_side_by_side_integration_and_scaling_are_required(self):
        for phrase in (
            "kind: \"gguf\"",
            "kind: \"strata\"",
            "fetch_plan()",
            "build_tokenizer()",
            "write_config()",
            "must not change the meaning or defaults of an existing GGUF entry",
            "Examples such as 12/24/32 GB cards or 1/2/4/8 cards are test shapes, **not product ceilings**",
            "Do not hard-code this machine's two-card layout",
            "Record which shapes are measured on hardware and which are covered only by host/mock tests",
            "Native context (1,048,576 tokens in metadata), implemented engine context, per-machine fit context",
        ):
            self.assertIn(phrase, self.flat)

    def test_benchmark_arms_keep_format_runtime_and_training_separate(self):
        arms = section(self.text, "### 6.1 Arms")
        for phrase in (
            "**A — current GGUF baseline**",
            "**B — native XPU candidate**",
            "**C — optional vLLM-XPU sidecar reference**",
            "**D — quality-recovery training fallback**",
            "without training",
            "not a clean format-only A/B",
            "not a wholesale replacement",
            "Not started in Phase 0",
            "Arm B is the decisive additive-path experiment",
        ):
            self.assertIn(phrase, arms)

    def test_throughput_gate_is_repeated_and_noise_aware(self):
        for phrase in (
            "Reuse `xeway_bench.py`",
            "repeated measurements",
            "**≥10% median aggregate decode improvement**",
            "**±5%** run-to-run drift is noise, not a win",
            "signed off before measurement",
            "engine binary SHA-256",
            "layout and card count",
            "concurrency/slots",
        ):
            self.assertIn(phrase, self.flat)

    def test_quality_gate_uses_fixed_probes_and_preregistered_tolerances(self):
        for phrase in (
            "**24 hard reasoning questions** (12 × 2 variants)",
            "**40 tool calls**",
            "identical prompts, scoring, decoding settings, and output-budget rules",
            "logits/hidden-state comparison",
            "greedy-token agreement",
            "KL/top-k tolerances",
            "currently **UNKNOWN**",
            "not invented after a candidate output looks acceptable",
        ):
            self.assertIn(phrase, self.flat)

    def test_capability_matrix_covers_the_process_and_required_rows(self):
        process_rows = matrix_rows(section(PROCESS.read_text(), "## 8. Copy-paste capability matrix"))
        self.assertEqual(set(process_rows), set(REQUIRED_CAPABILITIES))
        for capability in REQUIRED_CAPABILITIES:
            self.assertIn(capability, self.rows)
        self.assertIn("Reference implementation and parity oracle", self.rows)

    def test_every_native_capability_row_is_unknown_with_test_and_owner(self):
        self.assertGreaterEqual(len(self.rows), len(REQUIRED_CAPABILITIES) + 1)
        for capability, row in self.rows.items():
            with self.subTest(capability=capability):
                self.assertEqual(row["status"], "UNKNOWN")
                self.assertTrue(row["target"])
                self.assertTrue(row["evidence"])
                self.assertIn("Owner:", row["owner"])
        self.assertNotIn("| PASS |", self.matrix_text)
        self.assertNotIn("| PARTIAL |", self.matrix_text)
        self.assertNotIn("| FAIL |", self.matrix_text)

    def test_phase0_exit_keeps_evidence_and_authorization_open(self):
        exit_text = section(self.text, "## 8. Phase 0 exit checklist")
        for phrase in (
            "- [x] Baseline main-shard/MTP/mmproj pins and all 33 native LFS shard pins",
            "- [x] Native and base regular-file content hashes (20 + 20) and 24 reference-source file pins recorded",
            "- [x] Fetch and verify all 33 native main-shard LFS pins by size and SHA-256",
            "- [ ] Hash the 9 remaining GGUF baseline regular files",
            "- [ ] Sign off the Arm A mmproj choice",
            "- [ ] Complete a successful pinned reference forward/load and reproducible parity oracle",
            "- [ ] Produce reference tokenizer/processor token-ID and formatted-text goldens",
            "- [ ] Resolve native tensor roles, vision/video preprocessing, MTP/drafter mapping",
            "- [ ] Assign a named owner and concrete evidence path",
            "- [ ] Add host-only mocked tests",
            "- [ ] Obtain separate authorization before base-weight/kernel downloads",
            "the optimization backlog remains locked",
        ):
            self.assertIn(phrase, exit_text)
        self.assertNotIn("- [ ] Hash regular-file contents (20 native regular files", exit_text)
        self.assertNotIn("- [ ] Pin the reference implementation/version", exit_text)

    def test_local_quantization_result_constrains_the_hypothesis(self):
        for phrase in (
            "**80.4 against 94.5 tok/s**",
            "**380–400 GB/s**",
            "**63–65%**",
            "**608 GB/s**",
            "Do not narrow weights without a kernel that is cheaper a weight",
            "does not predict Qwen4 performance",
        ):
            self.assertIn(phrase, self.flat)


if __name__ == "__main__":
    unittest.main()
