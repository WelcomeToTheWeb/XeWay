# SPDX-FileCopyrightText: 2026 the XeWay contributors
# SPDX-License-Identifier: MIT
"""Host-only tests for the XeWay self-update path (no network, no installer run)."""
import hashlib
import importlib.machinery
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.argv = ["xeway"]
_loader = importlib.machinery.SourceFileLoader("xeway_cli_self_update", str(ROOT / "xeway"))
_spec = importlib.util.spec_from_loader("xeway_cli_self_update", _loader)
assert _spec is not None
X = importlib.util.module_from_spec(_spec)
_loader.exec_module(X)


class _Resp:
    def __init__(self, body: bytes):
        self._b = io.BytesIO(body)
        self.status = 200

    def read(self, n: int = -1):
        return self._b.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class SelfUpdate(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.here = self.root / "prefix"
        self.here.mkdir()
        self.state = self.root / "state"
        self.state.mkdir()
        for name, val in (("HERE", self.here), ("STATE", self.state),
                          ("SELF_UPDATE_FILE", self.state / "self-update.json"),
                          ("SYSTEM_INSTALL", False)):
            p = mock.patch.object(X, name, val)
            p.start()
            self.addCleanup(p.stop)
        self.payload = b"#!/bin/sh\necho installing\n"
        self.sha = hashlib.sha256(self.payload).hexdigest()
        self.latest = {
            "tag": "v9.9.9", "name": "XeWay 9.9.9", "body": "Notes\nline two",
            "url": "https://github.com/WelcomeToTheWeb/XeWay/releases/tag/v9.9.9",
            "published": "2026-12-27T00:00:00Z",
            "assets": [
                {"name": "SHA256SUMS", "url": "https://example/SHA256SUMS", "size": 60},
                {"name": "xeway-9.9.9-linux-x86_64.run", "url": "https://example/run",
                 "size": len(self.payload)},
            ],
        }

    def test_version_comparison_and_check(self):
        self.assertGreater(X._version_key("1.4.0"), X._version_key("1.3.9"))
        self.assertEqual(X._version_key("v1.3.0"), (1, 3, 0))
        with mock.patch.object(X, "latest_release_info", return_value=self.latest):
            info = X.check_self_update(refresh=True)
        self.assertTrue(info["update"])
        self.assertEqual((info["current"], info["latest"], info["tag"]), (X.__version__, "9.9.9", "v9.9.9"))
        self.assertFalse(info["source_checkout"])
        self.assertFalse(info["system_install"])
        with mock.patch.object(X, "latest_release_info", return_value={**self.latest, "tag": f"v{X.__version__}"}):
            self.assertFalse(X.check_self_update(refresh=True)["update"])
        # a source checkout is recognized by .git and never modified
        (self.here / ".git").write_text("gitdir: elsewhere\n")
        with mock.patch.object(X, "latest_release_info", return_value=self.latest):
            info = X.check_self_update(refresh=True)
        self.assertTrue(info["source_checkout"])
        ok, msg = X.run_self_update(info)
        self.assertFalse(ok)
        self.assertIn("source checkout", msg)

    def test_download_verifies_sha256sums_and_resumes(self):
        info = {"current": "1.0", "latest": "9.9.9", "tag": "v9.9.9", "update": True,
                "source_checkout": False, "system_install": False, "assets": self.latest["assets"]}
        sums = f"{self.sha}  xeway-9.9.9-linux-x86_64.run\n".encode()
        with mock.patch.object(X.urllib.request, "urlopen", side_effect=[_Resp(sums), _Resp(self.payload)]):
            got = X.download_self_update(info)
        path = Path(got["path"])
        self.assertEqual(path.read_bytes(), self.payload)
        self.assertEqual(got["sha256"], self.sha)
        self.assertEqual((got["mode"], got["asset"]), ("user", "xeway-9.9.9-linux-x86_64.run"))
        # already downloaded and matching: only SHA256SUMS is read, the release asset is not fetched again
        with mock.patch.object(X.urllib.request, "urlopen", side_effect=[_Resp(sums)]) as up:
            again = X.download_self_update(info)
        self.assertEqual(again["path"], path)
        self.assertEqual(up.call_count, 1)
        # a mismatch is refused and kept as .bad
        bad = {"current": "1.0", "latest": "8.8.8", "tag": "v8.8.8", "update": True,
               "source_checkout": False, "system_install": False,
               "assets": [{"name": "SHA256SUMS", "url": "https://example/s", "size": 10},
                          {"name": "xeway-8.8.8-linux-x86_64.run", "url": "https://example/r", "size": 2}]}
        bad_sums = f"{'0' * 64}  xeway-8.8.8-linux-x86_64.run\n".encode()
        with mock.patch.object(X.urllib.request, "urlopen", side_effect=[_Resp(bad_sums), _Resp(b"no")]):
            with self.assertRaises(ValueError):
                X.download_self_update(bad)

    def test_run_self_update_calls_normal_installer_for_user_install(self):
        info = {"current": "1.0", "latest": "9.9.9", "tag": "v9.9.9", "update": True,
                "source_checkout": False, "system_install": False, "assets": self.latest["assets"]}
        got = {"mode": "user", "asset": "xeway-9.9.9-linux-x86_64.run",
               "path": self.state / "updates" / "xeway-9.9.9-linux-x86_64.run", "version": "9.9.9",
               "sha256": self.sha}
        Path(got["path"]).parent.mkdir(parents=True)
        Path(got["path"]).write_bytes(self.payload)

        class FakePopen:
            def __init__(self, cmd, **kw):
                self.cmd = cmd
                self.stdout = iter(["==> Upgrading XeWay 1.0 to 9.9.9\n", "  ok program files\n"])
                self.returncode = 0

            def wait(self):
                return self.returncode

        seen = {}

        def popen(cmd, **kw):
            seen["cmd"] = cmd
            return FakePopen(cmd, **kw)

        with mock.patch.object(X, "download_self_update", return_value=got), \
                mock.patch.object(X.subprocess, "Popen", side_effect=popen):
            ok, msg = X.run_self_update(info)
        self.assertTrue(ok)
        self.assertIn("restart xeway", msg)
        self.assertEqual(seen["cmd"], ["sh", str(got["path"]), "--yes", "--prefix", str(self.here)])
        self.assertFalse(Path(got["path"]).exists())

    def test_cli_check_and_up_to_date(self):
        with mock.patch.object(X, "check_self_update", return_value={
                "current": X.__version__, "latest": X.__version__, "tag": f"v{X.__version__}",
                "update": False}):
            out = io.StringIO()
            with mock.patch("sys.stdout", out):
                rc = X.self_update_cli(["--check"])
        self.assertEqual(rc, 0)
        self.assertIn("up to date", out.getvalue())
        with mock.patch.object(X, "check_self_update", return_value={
                "current": "1.0", "latest": "9.9.9", "tag": "v9.9.9", "update": True,
                "url": "https://example/release", "body": "notes"}):
            out = io.StringIO()
            with mock.patch("sys.stdout", out):
                rc = X.self_update_cli(["--check"])
        self.assertEqual(rc, 0)
        self.assertIn("1.0 -> 9.9.9", out.getvalue())


if __name__ == "__main__":
    unittest.main()
