"""Local-storage checks for model, expert and PLE paths (no GPU, no real server).
Run: python3 -m unittest -q tests/test_storage.py"""
import importlib.machinery
import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.argv = ["xeway"]
_loader = importlib.machinery.SourceFileLoader("xeway_cli_storage", str(ROOT / "xeway"))
_spec = importlib.util.spec_from_loader("xeway_cli_storage", _loader)
assert _spec is not None
X = importlib.util.module_from_spec(_spec)
_loader.exec_module(X)


def mountinfo_line(mount: str, fstype: str, index: int = 1) -> str:
    esc = mount.replace("\\", "\\134").replace(" ", "\\040").replace("\t", "\\011")
    return f"{index} {index} 0:{index} / {esc} rw,relatime - {fstype} source rw"


class StorageWarnings(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.net = self.root / "share"
        self.local = self.root / "local"
        for d in (self.net / "models", self.net / "pack", self.local / "models"):
            d.mkdir(parents=True)
        self.mountinfo = self.root / "mountinfo"
        self.mountinfo.write_text("\n".join([
            mountinfo_line("/", "ext4", 1),
            mountinfo_line(str(self.net), "cifs", 2),
        ]) + "\n")
        p = mock.patch.object(X, "MOUNTINFO", self.mountinfo)
        p.start()
        self.addCleanup(p.stop)

    def test_mount_table_recognizes_network_and_local(self):
        self.assertEqual(X.filesystem_of(self.net / "models" / "a.gguf"), "cifs")
        self.assertEqual(X.filesystem_of(self.local / "models" / "a.gguf"), "ext4")
        self.assertIn("ext4", [fs for _, fs in X.mount_table()])

    def test_network_artifact_paths_warn_and_nested_pack_paths_are_deduped(self):
        cfg = {"args": [
            "--native", str(self.net / "models" / "main.gguf"),
            "--ple-gguf", str(self.net / "models" / "ple.gguf"),
            "--pack", str(self.net / "pack"),
            "--mtp", str(self.net / "pack" / "mtp-rt"),
        ]}
        paths = X.storage_paths(cfg)
        self.assertEqual([label for label, _ in paths], ["--native", "--ple-gguf", "--pack"])
        warnings = X.storage_warnings(cfg)
        self.assertEqual(len(warnings), 3)
        self.assertTrue(all("network storage (cifs)" in w and "local NVMe/SSD" in w for w in warnings))
        self.assertTrue(warnings[0].startswith("warning: --native "))
        self.assertTrue(warnings[1].startswith("warning: --ple-gguf "))

    def test_local_paths_do_not_warn(self):
        cfg = {"args": ["--native", str(self.local / "models" / "main.gguf"),
                        "--ple-gguf", str(self.local / "models" / "ple.gguf"),
                        "--pack", str(self.local / "pack")]}
        self.assertEqual(X.storage_warnings(cfg), [])

    def test_vision_mmproj_is_checked(self):
        cfg = {"args": ["--native", str(self.local / "models" / "main.gguf")],
               "vision": {"mmproj": str(self.net / "models" / "mmproj.gguf"),
                          "model": str(self.local / "models" / "main.gguf")}}
        self.assertEqual([label for label, _ in X.storage_paths(cfg)], ["--native", "vision.mmproj"])
        warnings = X.storage_warnings(cfg)
        self.assertEqual(len(warnings), 1)
        self.assertIn("vision.mmproj", warnings[0])

    def test_missing_mountinfo_is_silent(self):
        with mock.patch.object(X, "MOUNTINFO", self.root / "nope"):
            self.assertIsNone(X.filesystem_of(self.net / "models" / "main.gguf"))
            self.assertEqual(X.storage_warnings({"args": ["--native", str(self.net / "models" / "main.gguf")]}), [])


if __name__ == "__main__":
    unittest.main()
