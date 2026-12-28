"""R10 public-fetch tokenizer diagnostic regressions.

Run: python3 -m unittest discover -s tests -p 'test_r10_tokenizer_errors.py' -v
All subprocess and network boundaries are mocked. Filesystem normalization uses real temporary files.
"""
import copy
import importlib.machinery
import importlib.util
import json
import os
import re
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.argv = ["xeway"]
_loader = importlib.machinery.SourceFileLoader("xeway_r10_tokenizer_errors", str(ROOT / "xeway"))
_spec = importlib.util.spec_from_loader(_loader.name, _loader)
assert _spec is not None
X = importlib.util.module_from_spec(_spec)
_loader.exec_module(X)
REAL = object()


def path_count(text, path):
    pattern = r"(?<![A-Za-z0-9_.-])" + re.escape(str(path)) + r"(?![A-Za-z0-9_.-])"
    return len(re.findall(pattern, text))


class R10TokenizerErrors(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="r10-tokenizer-errors-", dir="/tmp/opencode")
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def base(self, name):
        case = self.root / name
        folder = case / "models" / "cfg"
        folder.mkdir(parents=True)
        artifact = folder / "model.gguf"
        artifact.write_bytes(b"good")
        configs = case / "configs"
        configs.mkdir()
        state = case / "state"
        state.mkdir()
        rel = case / "release"
        rel.mkdir()
        e = {"plain": True, "family": "generic", "title": "Generic", "repo": "org/repo",
             "revision": "rev", "arch": "test", "args": [], "max_ctx": 4096}
        t = {"id": "cfg", "label": "Q4", "tier": "Q4", "sub": "", "dir": folder,
             "files": [{"name": "model.gguf"}], "parts": [], "pack": None,
             "drafter": None, "drafter_pack": None, "mmproj": None}
        return {"case": case, "folder": folder, "artifact": artifact, "configs": configs,
                "state": state, "rel": rel, "e": e, "t": t}

    def raw_tokenizer(self, b, record_kind=None, vocab=None):
        tok = b["configs"] / "cfg" / "tokenizer"
        tok.mkdir(parents=True)
        vocab_path = tok / "vocab.json"
        template_path = tok / "chat_template.jinja"
        vocab_path.write_text(json.dumps(vocab or {"<think:6124c78e>": 3, "hello": 13}))
        template_path.write_text("{%- set HYTK = ':6124c78e' %}\n")
        user = b["case"] / "user-target"
        user.write_bytes(b"USER-TARGET")
        record = tok / X.HY4_SUFFIX_FILE
        if record_kind == "symlink":
            record.symlink_to(user)
        return tok, vocab_path, template_path, record, user

    def invoke(self, b, tokenizer=REAL, writer=REAL, run=REAL, drafter_error=None):
        said = []
        tokenizer_mock = (mock.Mock(wraps=X.build_tokenizer) if tokenizer is REAL
                          else mock.Mock(return_value=tokenizer))
        writer_mock = mock.Mock(wraps=X.write_config) if writer is REAL else writer
        if run is REAL:
            run_mock = mock.Mock(side_effect=AssertionError("unexpected subprocess.run"))
        elif isinstance(run, BaseException):
            run_mock = mock.Mock(side_effect=run)
        else:
            run_mock = mock.Mock(return_value=run)
        patches = [mock.patch.object(X, "CONFIGS", b["configs"]),
                   mock.patch.object(X, "STATE", b["state"]),
                   mock.patch.object(X, "capability_error", return_value=None),
                   mock.patch.object(X, "fetch_plan",
                                     return_value={"get": [], "link": {}, "bytes": 0, "warnings": []}),
                   mock.patch.object(X, "disk_need", return_value={"bytes": 0, "headroom": 0, "free": 1}),
                   mock.patch.object(X, "release_for", return_value=b["rel"]),
                   mock.patch.object(X, "default_release", return_value=b["rel"]),
                   mock.patch.object(X, "build_drafter_pack", return_value=drafter_error),
                   mock.patch.object(X, "build_tokenizer", tokenizer_mock),
                   mock.patch.object(X, "write_config", writer_mock),
                   mock.patch.object(X, "template_for", return_value=None),
                   mock.patch.object(X, "all_cards_cfg", side_effect=lambda cfg: copy.deepcopy(cfg)),
                   mock.patch.object(X, "running", return_value=None),
                   mock.patch.object(X, "drafter_enabled", return_value=True),
                   mock.patch.object(X, "models", return_value=[]),
                   mock.patch.object(X.subprocess, "Popen", side_effect=AssertionError("unexpected Popen")),
                   mock.patch.object(X.subprocess, "run", run_mock)]
        for patch in patches:
            patch.start()
        try:
            try:
                result = X.fetch(b["e"], b["t"], say=said.append)
                escaped = None
            except Exception as ex:
                result, escaped = None, ex
        finally:
            for patch in reversed(patches):
                patch.stop()
        return result, said, escaped, tokenizer_mock, writer_mock, run_mock

    def assert_contained_failure(self, result, said, escaped, tokenizer, writer):
        self.assertIsNone(escaped)
        self.assertIsNone(result)
        self.assertEqual(tokenizer.call_count, 1)
        self.assertEqual(writer.call_count, 0)
        text = "\n".join(said)
        self.assertEqual(text.count("tokenizer preparation failed"), 1, text)
        self.assertNotIn("xeway start cfg", text)
        self.assertNotIn("config: cfg.json", text)
        return text

    def test_sentinel_error_and_positive_control(self):
        b = self.base("sentinel")
        sentinel = f"TOKENIZER_ERROR_WITH_PATH={b['case'] / 'tokenizer-record.json'}"
        writer = mock.Mock(return_value="cfg")
        result, said, escaped, tokenizer, writer, _run = self.invoke(b, tokenizer=sentinel, writer=writer)
        text = self.assert_contained_failure(result, said, escaped, tokenizer, writer)
        tok = b["configs"] / "cfg" / "tokenizer"
        self.assertEqual(text.count(sentinel), 1, text)
        self.assertEqual(path_count(text, tok), 1, text)
        self.assertFalse((b["configs"] / "cfg.json").exists())

        positive = self.base("positive")
        writer = mock.Mock(return_value="cfg")
        result, said, escaped, tokenizer, writer, _run = self.invoke(positive, tokenizer=None, writer=writer)
        self.assertIsNone(escaped)
        self.assertEqual(result, "cfg")
        self.assertEqual(tokenizer.call_count, 1)
        self.assertEqual(writer.call_count, 1)
        self.assertNotIn("tokenizer preparation failed", "\n".join(said))

    def test_real_tokenizer_record_symlink_is_visible_and_preserved(self):
        b = self.base("record-symlink")
        b["e"]["tokenizer_suffix"] = ":6124c78e"
        tok, vocab, template, record, user = self.raw_tokenizer(b, "symlink")
        sentinel = b["configs"] / "cfg.json"
        sentinel.write_bytes(b"DO-NOT-OVERWRITE")
        before = {path: path.read_bytes() for path in (vocab, template, user, sentinel)}
        link = os.readlink(record)
        result, said, escaped, tokenizer, writer, _run = self.invoke(b)
        text = self.assert_contained_failure(result, said, escaped, tokenizer, writer)
        self.assertIn("tokenizer suffix record is unreadable", text)
        self.assertIn("unsafe local record", text)
        self.assertEqual(path_count(text, record), 1, text)
        self.assertEqual(path_count(text, tok), 1, text)
        self.assertTrue(record.is_symlink())
        self.assertEqual(os.readlink(record), link)
        for path, raw in before.items():
            self.assertEqual(path.read_bytes(), raw)

    def test_real_unsafe_vocab_and_normalization_collision(self):
        unsafe = self.base("unsafe-vocab")
        unsafe["e"]["tokenizer_suffix"] = ":6124c78e"
        tok, vocab, template, record, user = self.raw_tokenizer(unsafe)
        target = unsafe["case"] / "vocab-target"
        target.write_bytes(b"USER-VOCAB")
        vocab.unlink()
        vocab.symlink_to(target)
        before = target.read_bytes()
        result, said, escaped, tokenizer, writer, _run = self.invoke(unsafe)
        text = self.assert_contained_failure(result, said, escaped, tokenizer, writer)
        self.assertIn("the tokenizer vocab is unsafe", text)
        self.assertEqual(path_count(text, vocab), 1, text)
        self.assertEqual(path_count(text, tok), 1, text)
        self.assertTrue(vocab.is_symlink())
        self.assertEqual(target.read_bytes(), before)

        collision = self.base("normalization-collision")
        collision["e"]["tokenizer_suffix"] = ":6124c78e"
        tok, vocab, template, record, user = self.raw_tokenizer(
            collision, vocab={"<think:6124c78e>": 3, "<think>": 4, "hello": 13})
        before = {path: path.read_bytes() for path in (vocab, template, user)}
        result, said, escaped, tokenizer, writer, _run = self.invoke(collision)
        text = self.assert_contained_failure(result, said, escaped, tokenizer, writer)
        self.assertIn("already exists; refusing to mix token ids", text)
        self.assertEqual(path_count(text, tok), 1, text)
        self.assertFalse(record.exists())
        self.assertFalse((collision["configs"] / "cfg.json").exists())
        for path, raw in before.items():
            self.assertEqual(path.read_bytes(), raw)

    def test_real_tool_failure_is_visible_and_preserved(self):
        b = self.base("tool-failure")
        sentinel = f"TOOL_FAILURE_WITH_PATH={b['case'] / 'tool-tokenizer.json'}"
        completed = subprocess.CompletedProcess(args=["tokenizer-tool"], returncode=1,
                                                stdout="", stderr=sentinel + "\n")
        before = b["artifact"].read_bytes()
        result, said, escaped, tokenizer, writer, run = self.invoke(b, run=completed)
        text = self.assert_contained_failure(result, said, escaped, tokenizer, writer)
        self.assertEqual(run.call_count, 1)
        self.assertEqual(text.count(sentinel), 1, text)
        self.assertEqual(path_count(text, b["configs"] / "cfg" / "tokenizer"), 1, text)
        self.assertEqual(b["artifact"].read_bytes(), before)
        self.assertFalse((b["configs"] / "cfg" / "tokenizer").exists())
        self.assertFalse((b["configs"] / "cfg.json").exists())

    def test_mocked_path_boundary_matrix(self):
        cases = [
            ("suffix-dash", "suffix", "-lookalike"),
            ("suffix-underscore", "suffix", "_lookalike"),
            ("suffix-dot", "suffix", ".lookalike"),
            ("suffix-alphanumeric", "suffix", "2"),
            ("prefixed-longer-path", "prefixed", ""),
            ("external-artifact", "external", ""),
            ("actual-start", "actual", "start"),
            ("actual-middle", "actual", "middle"),
            ("actual-end", "actual", "end"),
            ("actual-delimiters", "actual", "delimiters"),
            ("artifact-vocab", "artifact", "vocab.json"),
            ("artifact-record", "artifact", X.HY4_SUFFIX_FILE),
        ]
        for name, kind, value in cases:
            with self.subTest(name=name):
                b = self.base("boundary-" + name)
                tok = b["configs"] / "cfg" / "tokenizer"
                other = None
                if kind == "suffix":
                    other = Path(str(tok) + value)
                    detail = f"R11_BOUNDARY={other / 'vocab.json'}"
                elif kind == "prefixed":
                    other = Path("prefix" + str(tok))
                    detail = f"R11_BOUNDARY={other / 'vocab.json'}"
                elif kind == "external":
                    other = b["case"] / "external.json"
                    detail = f"R11_BOUNDARY={other}"
                elif kind == "artifact":
                    other = tok / value
                    detail = f"R11_BOUNDARY={other}"
                elif kind == "actual":
                    details = {
                        "start": f"{tok}: R11_BOUNDARY",
                        "middle": f"R11_BOUNDARY at {tok} middle",
                        "end": f"R11_BOUNDARY at {tok}",
                        "delimiters": f"R11_BOUNDARY ({tok}), next",
                    }
                    detail = details[value]
                else:
                    raise AssertionError(kind)
                config = b["configs"] / "cfg.json"
                config.write_bytes(b"DO-NOT-OVERWRITE")
                before = {config: config.read_bytes(), b["artifact"]: b["artifact"].read_bytes()}
                writer = mock.Mock(return_value="cfg")
                result, said, escaped, tokenizer, writer, _run = self.invoke(b, tokenizer=detail, writer=writer)
                text = self.assert_contained_failure(result, said, escaped, tokenizer, writer)
                self.assertEqual(text.count(detail), 1, text)
                self.assertEqual(path_count(text, tok), 1, text)
                if other is not None:
                    self.assertEqual(path_count(text, other), 1, text)
                self.assertEqual(sum("tokenizer preparation failed" in message for message in said), 1)
                for path, raw in before.items():
                    self.assertEqual(path.read_bytes(), raw)

    def test_real_stale_record_identity_lookalike(self):
        b = self.base("real-identity-lookalike")
        b["e"]["tokenizer_suffix"] = ":6124c78e"
        tok, vocab, template, record, user = self.raw_tokenizer(b)
        initial_error = X.normalize_hy4_tokenizer(b["e"], b["t"], tok)
        self.assertIsNone(initial_error)
        data = json.loads(record.read_text())
        lookalike = Path(str(tok) + "-lookalike")
        data["revision"] = str(lookalike)
        record.write_text(json.dumps(data, ensure_ascii=False, indent=2))
        config = b["configs"] / "cfg.json"
        config.write_bytes(b"DO-NOT-OVERWRITE")
        tracked = (vocab, template, record, user, config, b["artifact"])
        before = {path: path.read_bytes() for path in tracked}
        writer = mock.Mock(return_value="cfg")
        result, said, escaped, tokenizer, writer, _run = self.invoke(b, writer=writer)
        text = self.assert_contained_failure(result, said, escaped, tokenizer, writer)
        self.assertEqual(text.count("the tokenizer suffix record is for"), 1, text)
        self.assertEqual(text.count(str(lookalike)), 1, text)
        self.assertEqual(path_count(text, lookalike), 1, text)
        self.assertEqual(path_count(text, tok), 1, text)
        self.assertEqual(path_count(text, record), 1, text)
        self.assertEqual(sum("tokenizer preparation failed" in message for message in said), 1)
        for path, raw in before.items():
            self.assertEqual(path.read_bytes(), raw)

    def test_valid_public_tokenizer_and_idempotent_control(self):
        b = self.base("valid-public")
        b["e"]["tokenizer_suffix"] = ":6124c78e"
        tok, vocab, template, record, user = self.raw_tokenizer(b)
        result, said, escaped, tokenizer, writer, _run = self.invoke(b)
        self.assertIsNone(escaped)
        self.assertEqual(result, "cfg")
        self.assertEqual(tokenizer.call_count, 1)
        self.assertEqual(writer.call_count, 1)
        self.assertEqual(json.loads(vocab.read_text()), {"<think>": 3, "hello": 13})
        self.assertIn("HYTK = ''", template.read_text())
        record_data = json.loads(record.read_text())
        self.assertIs(record_data["normalized"], True)
        self.assertEqual(stat.S_IMODE(os.lstat(record).st_mode), 0o600)
        self.assertEqual(user.read_bytes(), b"USER-TARGET")
        self.assertTrue((b["configs"] / "cfg.json").is_file())
        self.assertNotIn("tokenizer preparation failed", "\n".join(said))

        config = b["configs"] / "cfg.json"
        before = (config.read_bytes(), record.read_bytes(), vocab.read_bytes(), template.read_bytes())
        result, said, escaped, tokenizer, writer, _run = self.invoke(b)
        self.assertIsNone(escaped)
        self.assertEqual(result, "cfg")
        self.assertEqual(tokenizer.call_count, 1)
        self.assertEqual(writer.call_count, 1)
        self.assertEqual((config.read_bytes(), record.read_bytes(), vocab.read_bytes(), template.read_bytes()), before)
        self.assertNotIn("tokenizer preparation failed", "\n".join(said))

    def test_adjacent_drafter_error_remains_single(self):
        b = self.base("drafter-error")
        sentinel = f"DRAFTER_ERROR_WITH_PATH={b['case'] / 'drafter.pack'}"
        result, said, escaped, tokenizer, writer, _run = self.invoke(b, drafter_error=sentinel)
        self.assertIsNone(escaped)
        self.assertIsNone(result)
        self.assertEqual(tokenizer.call_count, 0)
        self.assertEqual(writer.call_count, 0)
        text = "\n".join(said)
        self.assertEqual(text.count(sentinel), 1, text)
        self.assertNotIn("tokenizer preparation failed", text)


if __name__ == "__main__":
    unittest.main()
