"""xeway's model updates (xeway-source.json, check_size, update_size), without the Hub or a GPU: the Hub's file list,
its commit dates and the download are given.
Run: python3 -m unittest discover -s tests"""
import contextlib
import hashlib
import importlib.machinery
import importlib.util
import io
import json
import os
import stat
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.argv = ["xeway"]
_loader = importlib.machinery.SourceFileLoader("xeway_cli_updates", str(ROOT / "xeway"))
_spec = importlib.util.spec_from_loader("xeway_cli_updates", _loader)
assert _spec is not None
X = importlib.util.module_from_spec(_spec)
_loader.exec_module(X)


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def update_row(**fields) -> dict:
    """A positive fixture in the complete shape emitted by check_size()."""
    row = {"family": "fam", "label": "Q8_0", "id": "m-q8-0", "config": "cfg-q8", "dir": "",
           "state": "current", "changed": [], "unknown": [], "errors": []}
    row.update(fields)
    return row


class Updates(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.dir = root / "models" / "m-Q8_0"
        self.dir.mkdir(parents=True)
        self.packs = root / "packs"
        self.packs.mkdir()
        self.state = root / "state"
        self.state.mkdir()
        names = ("STATE", "UPDATES_FILE", "PACKS_DIR", "hub_files_of", "hf_last_commits", "models", "running", "fetch",
                 "hf_sizes", "tp_halves", "make_tp_halves", "undo_layout")
        self.keep = {k: getattr(X, k) for k in names}
        X.STATE, X.UPDATES_FILE, X.PACKS_DIR = self.state, self.state / "updates.json", self.packs
        self.hub = {}          # name -> (sha256, last commit ISO date)
        self.commits_asked = 0
        self.pin_required = True       # unknown provenance fails closed; generic tests opt in explicitly

        def hub_files_of(e, t):
            return [{"repo": "org/m", "path": f"Q8_0/{n}", "dst": self.dir / n, "size": 3, "sha256": h,
                     "pin_required": self.pin_required, "main_file": True} for n, (h, _d) in self.hub.items()]

        def hf_last_commits(repo, paths):
            self.commits_asked += 1
            return {p: {"date": self.hub[p.split("/")[-1]][1], "title": "Official MTP update"} for p in paths}
        X.hub_files_of, X.hf_last_commits = hub_files_of, hf_last_commits
        X.undo_layout = lambda cfg: cfg
        self.e = {"family": "fam", "repo": "org/m", "geometry": "qwen4_35b_a3b"}
        self.t = {"label": "Q8_0", "id": "m-q8-0", "config": "cfg-q8", "dir": self.dir, "pack": self.packs / "m-q8_0"}

    def tearDown(self):
        for k, v in self.keep.items():
            setattr(X, k, v)
        self.tmp.cleanup()

    def put(self, name: str, data: bytes, mtime: float | None = None) -> Path:
        f = self.dir / name
        f.write_bytes(data)
        if mtime is not None:
            os.utime(f, (mtime, mtime))
        return f

    # ---- the record
    def test_local_sha256_is_kept_and_taken_again_after_a_change(self):
        f = self.put("a.gguf", b"one")
        self.assertIsNone(X.local_sha256(f))                       # not hashed, not asked to
        self.assertEqual(X.local_sha256(f, hash_now=True), sha(b"one"))
        rec = json.loads((self.dir / X.SOURCE_FILE).read_text())
        self.assertEqual(rec["files"]["a.gguf"]["sha256"], sha(b"one"))
        self.assertEqual(X.local_sha256(f), sha(b"one"))            # from the record now
        f.write_bytes(b"two")
        os.utime(f, (time.time() + 5, time.time() + 5))
        self.assertIsNone(X.local_sha256(f))                       # changed since: the record no longer holds
        self.assertEqual(X.local_sha256(f, hash_now=True), sha(b"two"))

    def test_source_write_preserves_fixed_temp_symlink_targets(self):
        root = Path(self.tmp.name)
        for label, target_name in (("artifact", "a.gguf"), ("arbitrary", "user-target.bin")):
            with self.subTest(target=target_name):
                folder = root / f"record-alias-{label}"
                folder.mkdir()
                artifact = folder / "a.gguf"
                artifact.write_bytes(b"good")
                target = folder / target_name
                if target != artifact:
                    target.write_bytes(b"USER-TARGET")
                before = target.read_bytes()
                fixed = folder / f"{X.SOURCE_FILE}.tmp"
                fixed.symlink_to(target.name)
                rec = {"files": {"a.gguf": {"sha256": sha(b"good")}}}
                X.source_write(folder, rec)
                record = folder / X.SOURCE_FILE
                self.assertTrue(record.is_file() and not record.is_symlink())
                self.assertEqual(json.loads(record.read_text()), rec)
                self.assertEqual(artifact.read_bytes(), b"good")
                self.assertEqual(target.read_bytes(), before)
                self.assertTrue(fixed.is_symlink())
                self.assertEqual(os.readlink(fixed), target.name)
                self.assertEqual(list(folder.glob(f".{X.SOURCE_FILE}.*.tmp")), [])

    def test_source_write_rejects_a_record_symlink_and_accepts_regular_records(self):
        root = Path(self.tmp.name)
        folder = root / "record-symlink"
        folder.mkdir()
        target = folder / "user-target.bin"
        target.write_bytes(b"USER-TARGET")
        record = folder / X.SOURCE_FILE
        record.symlink_to(target.name)
        with self.assertRaisesRegex(ValueError, "unsafe local record"):
            X.source_write(folder, {"files": {}})
        with self.assertRaisesRegex(ValueError, "unsafe local record"):
            X.source_read(folder)
        self.assertIn("unsafe local record", X._source_file_record(folder, "a.gguf")[1])
        self.assertTrue(record.is_symlink())
        self.assertEqual(os.readlink(record), target.name)
        self.assertEqual(target.read_bytes(), b"USER-TARGET")

        regular = root / "record-regular"
        regular.mkdir()
        X.source_write(regular, {"files": {}})                 # absent-record control
        rec = {"files": {"a.gguf": {"sha256": sha(b"good")}}}
        X.source_write(regular, rec)                           # existing regular-record control
        self.assertEqual(json.loads((regular / X.SOURCE_FILE).read_text()), rec)

    def test_source_write_failure_preserves_the_prior_record_and_removes_its_temp(self):
        record = self.dir / X.SOURCE_FILE
        prior = b'{"files": {"old.gguf": {"sha256": "old"}}}'
        record.write_bytes(prior)
        with mock.patch.object(X.os, "fdopen", side_effect=OSError("simulated record write failure")):
            with self.assertRaisesRegex(OSError, "simulated record write failure"):
                X.source_write(self.dir, {"files": {}})
        self.assertEqual(record.read_bytes(), prior)
        self.assertEqual(list(self.dir.glob(f".{X.SOURCE_FILE}.*.tmp")), [])

    def test_source_write_replace_failure_cleans_only_its_owned_temp(self):
        record = self.dir / X.SOURCE_FILE
        prior = b'{"files": {"old.gguf": {"sha256": "old"}}}'
        record.write_bytes(prior)
        owned, real_replace = [], Path.replace

        def replace(path, target):
            path = Path(path)
            if (Path(target) == record and path.parent == self.dir and
                    path.name.startswith(f".{X.SOURCE_FILE}.") and path.suffix == ".tmp"):
                owned.append(path)
                raise OSError("simulated record replace failure")
            return real_replace(path, target)

        with mock.patch.object(Path, "replace", new=replace):
            with self.assertRaisesRegex(OSError, "simulated record replace failure"):
                X.source_write(self.dir, {"files": {}})
        self.assertEqual(len(owned), 1)
        self.assertEqual(record.read_bytes(), prior)
        self.assertFalse(owned[0].exists())

    def test_source_write_cleanup_failure_names_the_original_error_and_owned_temp(self):
        record = self.dir / X.SOURCE_FILE
        prior = b'{"files": {"old.gguf": {"sha256": "old"}}}'
        record.write_bytes(prior)
        owned, real_replace, real_unlink = [], Path.replace, Path.unlink

        def replace(path, target):
            path = Path(path)
            if (Path(target) == record and path.parent == self.dir and
                    path.name.startswith(f".{X.SOURCE_FILE}.") and path.suffix == ".tmp"):
                owned.append(path)
                raise OSError("simulated record replace failure")
            return real_replace(path, target)

        def unlink(path, *args, **kwargs):
            if owned and Path(path) == owned[0]:
                raise OSError("simulated record temp cleanup failure")
            return real_unlink(path, *args, **kwargs)

        with mock.patch.object(Path, "replace", new=replace), mock.patch.object(Path, "unlink", new=unlink):
            with self.assertRaises(ValueError) as caught:
                X.source_write(self.dir, {"files": {}})
        message = str(caught.exception)
        self.assertEqual(len(owned), 1)
        self.assertIn("simulated record replace failure", message)
        self.assertIn("simulated record temp cleanup failure", message)
        self.assertIn(str(record), message)
        self.assertIn(str(owned[0]), message)
        self.assertEqual(record.read_bytes(), prior)
        self.assertTrue(owned[0].exists())                    # the explicit, owned leftover

    def test_updates_write_uses_the_same_owned_temp_primitive(self):
        target = self.state / "user-target.bin"
        target.write_bytes(b"USER-TARGET")
        fixed = self.state / f"{X.UPDATES_FILE.name}.tmp"
        fixed.symlink_to(target.name)
        payload = {"checked": 1, "sizes": []}
        X._updates_write(payload)
        self.assertEqual(json.loads(X.UPDATES_FILE.read_text()), payload)
        self.assertFalse(X.UPDATES_FILE.is_symlink())
        self.assertEqual(target.read_bytes(), b"USER-TARGET")
        self.assertTrue(fixed.is_symlink())
        self.assertEqual(os.readlink(fixed), target.name)

    # ---- the check
    def test_recorded_files_compare_by_sha256_even_at_the_same_size(self):
        self.put("a.gguf", b"old")
        X.source_note(self.dir, "a.gguf", sha(b"old"))
        self.hub = {"a.gguf": (sha(b"new"), "2026-12-07T14:04:00.000Z")}   # same 3 bytes, other content
        u = X.check_size(self.e, self.t)
        self.assertEqual(u["state"], "update")
        self.assertEqual(u["changed"][0]["name"], "a.gguf")
        self.assertEqual(u["changed"][0]["title"], "Official MTP update")
        self.assertIn("2026-12-07", X.update_words(u))
        self.hub = {"a.gguf": (sha(b"old"), "2026-12-01T00:00:00.000Z")}
        self.assertEqual(X.check_size(self.e, self.t)["state"], "current")

    def test_dates_never_approve_or_condemn_pinned_content(self):
        written = time.time() - 86400
        self.put("a.gguf", b"aaa", written)
        self.put("b.gguf", b"bbb", written)
        before = time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime(written - 3600))
        after = time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime(written + 3600))
        # The old date cannot approve corrupt a.gguf; the newer date cannot condemn valid b.gguf.
        self.hub = {"a.gguf": (sha(b"zzz"), before), "b.gguf": (sha(b"bbb"), after)}
        u = X.check_size(self.e, self.t)
        self.assertEqual([c["name"] for c in u["changed"]], ["a.gguf"])
        self.assertEqual(u["changed"][0]["local"], sha(b"aaa"))
        self.assertNotIn("by", u["changed"][0])
        rec = json.loads((self.dir / X.SOURCE_FILE).read_text())
        self.assertEqual(rec["files"]["a.gguf"]["sha256"], sha(b"aaa"))  # actual bytes, never the Hub pin by date
        self.assertNotIn("by", rec["files"]["a.gguf"])
        self.assertEqual(rec["files"]["b.gguf"]["sha256"], sha(b"bbb"))

    def test_missing_pin_is_unknown_not_current(self):
        self.put("a.gguf", b"aaa")
        self.hub = {"a.gguf": (None, "2020-01-01T00:00:00Z")}
        u = X.check_size(self.e, self.t)
        self.assertEqual((u["state"], u["unknown"]), ("unknown", ["a.gguf"]))
        self.assertFalse((self.dir / X.SOURCE_FILE).exists())

    def test_generic_missing_pin_keeps_the_documented_legacy_policy(self):
        self.pin_required = False
        self.put("a.gguf", b"aaa")
        self.hub = {"a.gguf": (None, "2020-01-01T00:00:00Z")}
        u = X.check_size(self.e, self.t)
        self.assertEqual((u["state"], u["unknown"]), ("current", []))
        self.assertEqual(self.commits_asked, 0)
        self.assertFalse((self.dir / X.SOURCE_FILE).exists())

    def test_generic_no_record_date_policy_and_forced_content_checks(self):
        self.pin_required = False
        written = time.time() - 86400
        before = time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime(written - 3600))
        after = time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime(written + 3600))
        cases = (("generic-corrupt-default", b"aaa", b"zzz", before, False, "current", 0),
                 ("generic-valid-default", b"bbb", b"bbb", before, False, "current", 0),
                 ("generic-corrupt-forced", b"aaa", b"zzz", before, True, "update", 1),
                 ("generic-valid-forced", b"bbb", b"bbb", before, True, "current", 1),
                 ("generic-newer-hub-default", b"bbb", b"bbb", after, False, "update", 0))
        real_sha = X.sha256_of
        for name, payload, expected, date, forced, state, read_count in cases:
            with self.subTest(name=name):
                self.put(name, payload, written)
                self.hub = {name: (sha(expected), date)}
                reads = []

                def counting_sha(path):
                    reads.append(Path(path))
                    return real_sha(path)

                with mock.patch.object(X, "sha256_of", side_effect=counting_sha):
                    u = X.check_size(self.e, self.t, hash_now=forced)
                self.assertEqual(u["state"], state)
                self.assertEqual(len(reads), read_count)
                record = X.source_read(self.dir).get("files", {}).get(name)
                if forced:
                    self.assertEqual(record["sha256"], sha(payload))
                    self.assertNotIn("by", record)
                elif state == "current":
                    self.assertEqual(record["sha256"], sha(expected))
                    self.assertEqual(record["by"], "date")   # explicit generic legacy; no content read occurred
                else:
                    self.assertIsNone(record)
                    self.assertEqual(u["changed"][0]["by"], "date")
                    self.assertIsNone(u["changed"][0]["local"])

    def test_pinned_and_unknown_provenance_cannot_use_generic_dates(self):
        written = time.time() - 86400
        before = time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime(written - 3600))
        for mode in ("pinned-only", "catalog-pin", "explicit-part", "malformed-provenance"):
            with self.subTest(mode=mode):
                name = mode + ".gguf"
                path = f"Q8_0/{name}"
                self.put(name, b"aaa", written)
                self.hub = {name: (sha(b"zzz"), before)}
                self.pin_required = None if mode == "malformed-provenance" else False
                e = dict(self.e)
                if mode == "pinned-only":
                    e["pinned_only"] = True
                elif mode == "catalog-pin":
                    e["pin"] = {path: (3, sha(b"zzz"))}
                elif mode == "explicit-part":
                    e["parts"] = [("org/m", path, 3, sha(b"zzz"))]
                u = X.check_size(e, self.t)
                self.assertEqual(u["state"], "update")
                self.assertEqual(u["changed"][0]["local"], sha(b"aaa"))
                self.assertNotIn("by", u["changed"][0])
                record = X.source_read(self.dir)["files"][name]
                self.assertEqual(record["sha256"], sha(b"aaa"))
                self.assertNotIn("by", record)

    def test_main_file_flag_must_be_explicit_true_for_legacy_dates(self):
        written = time.time() - 86400
        before = time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime(written - 3600))
        cases = (("missing", None), ("none", None), ("false", False), ("zero", 0), ("one", 1),
                 ("string", "true"), ("list", []), ("object", {}))
        for label, flag in cases:
            with self.subTest(flag=label):
                name = f"main-{label}.gguf"
                artifact = self.put(name, b"aaa", written)
                path = f"Q8_0/{name}"
                x = {"repo": "org/m", "path": path, "dst": artifact, "size": 3, "sha256": sha(b"zzz"),
                     "pin_required": False}
                if label != "missing":
                    x["main_file"] = flag
                self.assertTrue(X._update_pin_required(self.e, x))
                with mock.patch.object(X, "hub_files_of", return_value=[x]), \
                        mock.patch.object(X, "hf_last_commits", return_value={path: {"date": before}}):
                    u = X.check_size(self.e, self.t)
                self.assertEqual(u["state"], "update")
                self.assertEqual(u["changed"][0]["local"], sha(b"aaa"))
                record = X.source_read(self.dir)["files"][name]
                self.assertEqual(record["sha256"], sha(b"aaa"))
                self.assertNotIn("by", record)
        self.assertFalse(X._update_pin_required(self.e, {"path": "Q8_0/main.gguf", "main_file": True,
                                                         "pin_required": False}))

    def test_generic_stale_record_does_not_fall_back_to_dates(self):
        self.pin_required = False
        written = time.time() - 86400
        artifact = self.put("a.gguf", b"aaa", written)
        X.source_note(self.dir, artifact.name, sha(b"aaa"))
        recorded_mtime = X.source_read(self.dir)["files"][artifact.name]["mtime"]
        artifact.write_bytes(b"zzz")
        os.utime(artifact, (recorded_mtime, recorded_mtime))
        before = time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime(written - 3600))
        self.hub = {"a.gguf": (sha(b"aaa"), before)}
        u = X.check_size(self.e, self.t)
        self.assertEqual(u["state"], "update")
        self.assertEqual(u["changed"][0]["local"], sha(b"zzz"))
        self.assertNotIn("by", u["changed"][0])

    def test_hash_now_settles_without_the_dates(self):
        self.put("a.gguf", b"aaa")
        self.hub = {"a.gguf": (sha(b"aaa"), "")}
        self.assertEqual(X.check_size(self.e, self.t, hash_now=True)["state"], "current")
        self.assertEqual(self.commits_asked, 0)

    def test_no_record_valid_and_corrupt_files_are_hashed_forced_or_not(self):
        real_sha = X.sha256_of
        for name, payload, expected, forced, state in (("corrupt-default", b"aaa", b"zzz", False, "update"),
                                                       ("corrupt-forced", b"bbb", b"zzz", True, "update"),
                                                       ("valid-default", b"aaa", b"aaa", False, "current"),
                                                       ("valid-forced", b"bbb", b"bbb", True, "current")):
            with self.subTest(name=name):
                self.put(name, payload)
                self.hub = {name: (sha(expected), "2020-01-01T00:00:00Z")}
                reads = []

                def counting_sha(path):
                    reads.append(Path(path))
                    return real_sha(path)

                with mock.patch.object(X, "sha256_of", side_effect=counting_sha):
                    u = X.check_size(self.e, self.t, hash_now=forced)
                self.assertEqual(u["state"], state)
                self.assertEqual(reads, [self.dir / name])
                record = X.source_read(self.dir)["files"][name]
                self.assertEqual(record["sha256"], sha(payload))
                self.assertNotIn("by", record)

    def test_unreadable_pinned_content_is_unknown(self):
        self.put("a.gguf", b"aaa")
        self.hub = {"a.gguf": (sha(b"aaa"), "2020-01-01T00:00:00Z")}
        with mock.patch.object(X, "local_sha256", return_value=None):
            u = X.check_size(self.e, self.t)
        self.assertEqual((u["state"], u["unknown"]), ("unknown", ["a.gguf"]))

    def test_auxiliary_pin_provenance_overrides_mutable_and_unlisted_records(self):
        dst = self.dir / "mmproj.gguf"
        mutable = {"path": "mmproj.gguf", "size": 3, "lfs": {"size": 3, "oid": sha(b"zzz")}}
        generic = X.hub_file_record(self.e, "org/m", "mmproj.gguf", dst, mutable)
        self.assertTrue(generic["pin_required"])
        self.assertFalse(generic["main_file"])
        self.assertEqual(generic["sha256"], sha(b"zzz"))
        unlisted = X.hub_file_record(self.e, "org/m", "mmproj.gguf", dst, None)
        self.assertTrue(unlisted["pin_required"])

        e = dict(self.e, mmproj={"path": "mmproj.gguf", "size": 3, "sha256": sha(b"aaa")})
        pinned = X.hub_file_record(e, "org/m", "mmproj.gguf", dst, mutable)
        self.assertTrue(pinned["pin_required"])
        self.assertEqual((pinned["size"], pinned["sha256"]), (3, sha(b"aaa")))

    def test_real_hub_files_provenance_limits_dates_to_generic_main(self):
        written = time.time() - 86400
        main = self.put("main.gguf", b"aaa", written)
        mmproj = self.put("mmproj.gguf", b"bbb", written)
        drafter = self.put("drafter.gguf", b"ccc", written)
        e = dict(self.e, mmproj={"repo": "org/m", "path": mmproj.name, "size": 3},
                 drafter=drafter.name, drafter_path=drafter.name)
        t = dict(self.t, files=[{"path": f"Q8_0/{main.name}", "name": main.name, "size": 3,
                                  "sha256": sha(b"zzz"), "pin_required": False}],
                 parts=[], drafter=drafter, drafter_path=drafter.name)
        records = [{"path": p.name, "size": 3, "lfs": {"oid": sha(b"zzz")}} for p in (mmproj, drafter)]
        real_hub_files_of = self.keep["hub_files_of"]
        reads = []
        real_sha = X.sha256_of

        def counting_sha(path):
            reads.append(Path(path))
            return real_sha(path)

        with mock.patch.object(X, "hub_files_of", real_hub_files_of), \
                mock.patch.object(X, "hf_files", return_value=records), \
                mock.patch.object(X, "drafter_enabled", return_value=True), \
                mock.patch.object(X, "hf_last_commits",
                                  side_effect=lambda _repo, paths: {p: {"date": "2020-01-01T00:00:00Z"} for p in paths}), \
                mock.patch.object(X, "sha256_of", side_effect=counting_sha):
            files = X.hub_files_of(e, t)
            by_name = {x["dst"].name: x for x in files}
            self.assertFalse(by_name[main.name]["pin_required"])
            self.assertTrue(by_name[main.name]["main_file"])
            for auxiliary in (mmproj, drafter):
                self.assertTrue(by_name[auxiliary.name]["pin_required"])
                self.assertFalse(by_name[auxiliary.name]["main_file"])
            result = X.check_size(e, t, False)

        self.assertEqual(result["state"], "update")       # the auxiliary changes still require content proof
        self.assertEqual({c["name"] for c in result["changed"]}, {mmproj.name, drafter.name})
        self.assertNotIn(main, reads)                     # only the generic MAIN file uses the old date
        self.assertEqual(set(reads), {mmproj, drafter})
        records = X.source_read(self.dir)["files"]
        self.assertEqual(records[main.name]["by"], "date")
        for auxiliary in (mmproj, drafter):
            self.assertEqual(records[auxiliary.name]["sha256"], sha(auxiliary.read_bytes()))
            self.assertNotIn("by", records[auxiliary.name])

    def test_unlisted_auxiliary_is_unknown_and_update_run_continues(self):
        good = b"aaa"
        main = self.put("main.gguf", good)
        self.put("mmproj.gguf", b"zzz")
        e = dict(self.e, mmproj={"repo": "org/m", "path": "mmproj.gguf", "size": 3, "sha256": sha(b"zzz")})
        t = dict(self.t, files=[{"path": f"Q8_0/{main.name}", "name": main.name, "size": 3,
                                  "sha256": sha(good), "pin_required": True}],
                 parts=[], drafter=None, drafter_path=None, installed=True)
        good_e = {"family": "good", "repo": "org/m"}
        good_t = dict(t, label="good", id="good", config="good")
        real_hub_files_of = self.keep["hub_files_of"]
        with mock.patch.object(X, "hub_files_of", real_hub_files_of), \
                mock.patch.object(X, "hf_files", return_value=[]):
            direct = X.check_size(e, t, False)
        self.assertEqual(direct["state"], "unknown")
        self.assertEqual(direct["unknown"], ["mmproj.gguf"])
        self.assertIn("not listed", direct["errors"][0]["error"])
        self.assertEqual(X.source_read(self.dir)["files"][main.name]["sha256"], sha(good))

        def sizes(family, refresh=False):
            return [t if family is e else good_t]

        with mock.patch.object(X, "CATALOG", [e, good_e]), \
                mock.patch.object(X, "hf_sizes", side_effect=sizes), \
                mock.patch.object(X, "hub_files_of", real_hub_files_of), \
                mock.patch.object(X, "hf_files", return_value=[]), \
                mock.patch.object(X, "models", return_value=[]):
            rows = X.check_updates(False, say=lambda _s: None)
        self.assertEqual([row["state"] for row in rows], ["unknown", "current"])
        self.assertEqual(rows[1]["family"], "good")

    def test_malformed_record_is_unknown_and_other_files_continue(self):
        bad = self.put("bad.gguf", b"aaa")
        good = self.put("good.gguf", b"bbb")
        (self.dir / X.SOURCE_FILE).write_text(json.dumps({"files": {bad.name: "not-an-object"}}))
        t = dict(self.t, files=[{"path": f"Q8_0/{p.name}", "name": p.name, "size": 3,
                                  "sha256": sha(p.read_bytes()), "pin_required": p != bad}
                                 for p in (bad, good)], parts=[], drafter=None, drafter_path=None)
        with mock.patch.object(X, "hub_files_of", self.keep["hub_files_of"]):
            result = X.check_size(self.e, t, False)
        self.assertEqual(result["state"], "unknown")
        self.assertIn(bad.name, result["unknown"])
        self.assertNotIn(good.name, result["unknown"])
        self.assertIn("malformed local record", result["errors"][0]["error"])
        with self.assertRaisesRegex(ValueError, "malformed local record entry"):
            X.local_sha256(bad)
        records = X.source_read(self.dir)["files"]
        self.assertEqual(records[bad.name], "not-an-object")
        self.assertEqual(records[good.name]["sha256"], sha(b"bbb"))

    # ---- the update
    def users(self, running=False):
        cfg = {"args": ["--native", str(self.dir / "a.gguf")]}
        X.models = lambda: [{"id": "cfg-q8", "cfg": cfg}]
        X.running = lambda i=None: {"id": i} if running else None

    def test_update_refuses_a_running_model_and_moves_nothing(self):
        self.put("a.gguf", b"old")
        X.source_note(self.dir, "a.gguf", sha(b"old"))
        self.hub = {"a.gguf": (sha(b"new"), "2026-12-07T14:04:00.000Z")}
        self.users(running=True)
        with self.assertRaises(ValueError):
            X.update_size(self.e, self.t, say=lambda *_: None)
        self.assertTrue((self.dir / "a.gguf").is_file())

    def test_update_moves_aside_what_changed_and_what_was_made_from_it(self):
        self.put("a.gguf", b"old")
        self.put("b.gguf", b"bbb")
        for n, b in (("a.gguf", b"old"), ("b.gguf", b"bbb")):
            X.source_note(self.dir, n, sha(b))
        self.hub = {"a.gguf": (sha(b"new"), "2026-12-07T14:04:00.000Z"),
                    "b.gguf": (sha(b"bbb"), "2026-12-01T00:00:00Z")}
        self.users()
        (self.packs / "m-q8_0").mkdir()
        halves = [self.dir / "tp2-r0", self.dir / "tp2-r1"]
        for h in halves:
            h.mkdir()
            (h / "a.gguf").write_bytes(b"half")
        hpacks = [self.packs / "m-q8_0-tp2-r0", self.packs / "m-q8_0-tp2-r1"]
        for p in hpacks:
            p.mkdir()
        X.tp_halves = lambda cfg: {"native": [str(h / "a.gguf") for h in halves], "pack": [str(p) for p in hpacks]}
        conv = self.state / "conv-save-cfg-q8-tensor"
        conv.mkdir()
        fetched, remade = [], []

        def fetch(e, t, say=print, progress=None):
            fetched.append(t["label"])
            self.put("a.gguf", b"new")
            return "cfg-q8"
        X.fetch, X.hf_sizes = fetch, lambda e, refresh=False: [self.t]
        X.make_tp_halves = lambda m, say=print, progress=None: remade.append(m["id"]) or True
        self.assertTrue(X.update_size(self.e, self.t, say=lambda *_: None))
        aside = next(self.dir.glob(".aside-*"))
        self.assertEqual((aside / "a.gguf").read_bytes(), b"old")              # the old file kept, not deleted
        self.assertTrue((aside / "tp2-r0").is_dir() and (aside / "tp2-r1").is_dir())
        self.assertEqual((self.dir / "b.gguf").read_bytes(), b"bbb")           # unchanged: left where it is
        self.assertFalse((self.packs / "m-q8_0").exists())
        self.assertTrue(all(not p.exists() for p in hpacks))
        self.assertFalse(conv.exists())
        self.assertTrue(any(self.state.glob("conv-save-cfg-q8-tensor.aside-*")))
        self.assertEqual((fetched, remade), (["Q8_0"], ["cfg-q8"]))

    def run_changed_update(self, malformed, fetch_result="cfg-q8"):
        changed = self.put("changed.gguf", b"evil")
        bad = self.put("bad.gguf", b"good")
        if malformed:
            (self.dir / X.SOURCE_FILE).write_text(json.dumps({"files": {"bad.gguf": "not-an-object"}}))
        self.hub = {name: (sha(b"good"), "2026-12-07T14:04:00.000Z") for name in ("changed.gguf", "bad.gguf")}

        def files(e, t):
            return [{"repo": "org/m", "path": f"Q8_0/{p.name}", "dst": p, "size": 4, "sha256": sha(b"good"),
                     "pin_required": True, "main_file": True} for p in (changed, bad)]

        def fetch(e, t, say=print, progress=None):
            changed.write_bytes(b"good")
            X.source_note(self.dir, changed.name, sha(b"good"))
            return fetch_result

        X.models = lambda: []
        X.hf_sizes = lambda e, refresh=False: [self.t]
        X.fetch = fetch
        said = []
        with mock.patch.object(X, "hub_files_of", files):
            result = X.update_size(self.e, self.t, say=said.append)
        stored = next(row for row in X.known_updates()["sizes"] if row["id"] == self.t["id"])
        return result, said, stored

    def test_update_size_rejects_unknown_final_content_state(self):
        result, said, stored = self.run_changed_update(malformed=True)
        self.assertFalse(result)
        self.assertEqual(stored["state"], "unknown")
        self.assertIn("bad.gguf", stored["unknown"])
        self.assertTrue(stored["errors"])
        self.assertTrue(any("unknown files: bad.gguf" in line for line in said), said)
        self.assertFalse(any("up to date with the Hub" in line for line in said), said)

    def test_update_size_accepts_clean_final_content_state(self):
        result, said, stored = self.run_changed_update(malformed=False)
        self.assertTrue(result)
        self.assertEqual(stored["state"], "current")
        self.assertEqual((stored["unknown"], stored["errors"]), ([], []))
        self.assertTrue(any("up to date with the Hub" in line for line in said), said)

    def test_update_size_rechecks_committed_content_when_fetch_is_incomplete(self):
        result, said, stored = self.run_changed_update(malformed=False, fetch_result=None)
        self.assertFalse(result)
        self.assertEqual(stored["state"], "current")
        self.assertEqual((stored["unknown"], stored["errors"]), ([], []))
        self.assertEqual((self.dir / "changed.gguf").read_bytes(), b"good")
        self.assertEqual(X.source_read(self.dir)["files"]["changed.gguf"]["sha256"], sha(b"good"))
        self.assertTrue(any("no rollback is implied" in line and "final content state current" in line
                            for line in said), said)
        self.assertFalse(any("up to date with the Hub" in line for line in said), said)

    def check_with(self, sizes):
        """check_updates over two families; `sizes`: family -> its sizes, or the error its repo answers with."""
        fams = [{"family": f, "repo": f"org/{f}"} for f in ("a", "b")]
        keep = {k: getattr(X, k) for k in ("CATALOG", "family_of", "check_size")}

        def hf_sizes(e, refresh=False):
            if isinstance(sizes[e["family"]], Exception):
                raise sizes[e["family"]]
            return sizes[e["family"]]
        X.CATALOG, X.hf_sizes = fams, hf_sizes
        X.models = lambda: [{"id": f["family"], "error": None, "f": f} for f in fams]
        X.family_of = lambda m: m["f"]
        X.check_size = lambda e, t, h=False: update_row(family=e["family"], label="Q8", id=e["family"],
                                                        config=e["family"], state=t["state"])
        try:
            return X.check_updates(say=lambda s: None)
        finally:
            for k, v in keep.items():
                setattr(X, k, v)

    def test_a_check_that_fails_keeps_what_is_known(self):
        size = lambda s: [{"installed": True, "state": s}]                        # noqa: E731
        self.check_with({"a": size("update"), "b": size("current")})
        before = X.UPDATES_FILE.read_text()
        rows = self.check_with({"a": OSError("offline"), "b": OSError("offline")})
        self.assertEqual({r["state"] for r in rows}, {"failed"})
        self.assertEqual(X.UPDATES_FILE.read_text(), before)
        self.assertIn("did not answer", X.updates_words(rows)[0])
        rows = self.check_with({"a": OSError("offline"), "b": size("current")})   # one of the two answers
        kept = {s["family"]: s["state"] for s in json.loads(X.UPDATES_FILE.read_text())["sizes"]}
        self.assertEqual(kept, {"a": "update", "b": "current"})
        self.assertIn("could not be checked", X.updates_words(rows)[0])

    def test_words_call_only_what_is_current_current(self):
        row = lambda s: update_row(id="m", config="m", state=s)                     # noqa: E731
        self.assertEqual(X.updates_words([row("current")]), ("every installed model is current", True))
        self.assertFalse(X.updates_words([row("unknown")])[1])
        self.assertIn("m has newer files", X.updates_words([row("update"), row("current")])[0])

    def test_status_names_a_known_update(self):
        X.UPDATES_FILE.write_text(json.dumps({"checked": 1, "sizes": [
            update_row(state="update", changed=[{"name": "a.gguf", "date": "2026-12-07T14:04:00Z",
                                                 "title": "Official MTP update"}])]}))
        self.assertEqual(X.update_of("cfg-q8")["label"], "Q8_0")
        self.assertIsNone(X.update_of("other"))
        line = "update: " + X.update_words(X.update_of("cfg-q8"))
        self.assertIn("a.gguf", line)
        self.assertIn('"Official MTP update"', line)


class R8RecordSafety(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.root = Path(self.tmp.name)
        self.state = self.root / "state"
        self.state.mkdir()
        self.updates = self.state / "updates.json"
        self.names = ("STATE", "UPDATES_FILE", "CATALOG", "MODELS_DIR", "PACKS_DIR", "CONFIGS")
        self.keep = {name: getattr(X, name) for name in self.names}
        X.STATE, X.UPDATES_FILE, X.CATALOG = self.state, self.updates, []
        X.MODELS_DIR, X.PACKS_DIR, X.CONFIGS = self.root / "models", self.root / "packs", self.root / "configs"

    def tearDown(self):
        for name, value in self.keep.items():
            setattr(X, name, value)
        self.tmp.cleanup()

    def test_unsafe_update_record_is_rejected_before_read_and_contained_by_callers(self):
        payload = json.dumps({"checked": 123, "sizes": [
            update_row(id="unsafe", config="cfg", state="update")
        ]}).encode()
        target = self.root / "state-target.json"
        target.write_bytes(payload)
        self.updates.symlink_to(target)
        real_read_text = Path.read_text

        def read_text(path, *args, **kwargs):
            if Path(path) == self.updates:
                raise AssertionError("an unsafe updates record reached read_text")
            return real_read_text(path, *args, **kwargs)

        with mock.patch.object(Path, "read_text", new=read_text):
            with self.assertRaisesRegex(ValueError, "unsafe local record"):
                X.known_updates()
            with self.assertRaisesRegex(ValueError, "unsafe local record"):
                X.update_of("cfg")
            said = []
            rows = X.check_updates(say=said.append)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["state"], "error")
        self.assertEqual(rows[0]["record_path"], str(self.updates))
        self.assertIn("unsafe local record", rows[0]["error"])
        self.assertTrue(any("unsafe local record" in line and str(self.updates) in line for line in said), said)
        self.assertTrue(self.updates.is_symlink())
        self.assertEqual(target.read_bytes(), payload)

        with mock.patch.object(X, "router_settings", return_value={"on": False}):
            lines = X.status_lines(snaps=[], with_xpus=False)
        self.assertTrue(any(str(self.updates) in line and "update state is unknown" in line for line in lines), lines)
        self.assertEqual(target.read_bytes(), payload)

    def test_regular_update_read_fault_has_lstat_then_read_order_and_positive_controls(self):
        payload = json.dumps({"checked": 123, "sizes": [
            update_row(id="cfg", config="cfg", state="update")
        ]}).encode()
        self.updates.write_bytes(payload)
        st = os.lstat(self.updates)
        self.assertTrue(stat.S_ISREG(st.st_mode))
        self.assertFalse(stat.S_ISLNK(st.st_mode))
        events = []
        real_lstat, real_read_text = X.os.lstat, Path.read_text

        def lstat(path):
            if Path(path) == self.updates:
                events.append("lstat")
            return real_lstat(path)

        def read_text(path, *args, **kwargs):
            if Path(path) == self.updates:
                events.append("read")
                raise PermissionError("simulated regular updates read permission failure")
            return real_read_text(path, *args, **kwargs)

        with mock.patch.object(X.os, "lstat", new=lstat), mock.patch.object(Path, "read_text", new=read_text):
            with self.assertRaisesRegex(PermissionError, "simulated regular updates read"):
                X.known_updates()
            self.assertEqual(events, ["lstat", "read"])
            events.clear()
            said = []
            rows = X.check_updates(say=said.append)
        self.assertEqual(events, ["lstat", "lstat", "read"])  # raw prior snapshot, then strict known_updates read
        self.assertEqual(rows[0]["state"], "error")
        self.assertIn("PermissionError", rows[0]["error"])
        self.assertIn(str(self.updates), rows[0]["error"])
        self.assertEqual(self.updates.read_bytes(), payload)       # no fallback write hid the read failure
        self.assertTrue(any("simulated regular updates read" in line for line in said), said)

        self.updates.unlink()
        self.assertEqual(X.known_updates(), {})                   # genuinely absent control
        self.assertIsNone(X.update_of("cfg"))
        self.updates.write_bytes(payload)
        self.assertEqual(X.known_updates()["checked"], 123)        # valid regular control
        self.assertEqual(X.update_of("cfg")["id"], "cfg")
        nullable = json.loads(payload)
        nullable["sizes"][0]["config"] = None                    # check_size() legitimately records no config as null
        self.updates.write_text(json.dumps(nullable))
        self.assertIsNone(X.known_updates()["sizes"][0]["config"])
        nullable["sizes"][0]["config"] = []
        self.updates.write_text(json.dumps(nullable))
        with self.assertRaisesRegex(ValueError, "size config must be a string or null"):
            X.known_updates()
        self.updates.write_text("{}")
        with self.assertRaisesRegex(ValueError, "expected a nonempty object"):
            X.known_updates()
        said = []
        rows = X.check_updates(say=said.append)
        self.assertEqual(rows[0]["state"], "error")
        self.assertEqual(self.updates.read_text(), "{}")           # no fallback write hid the malformed record
        self.assertTrue(any("expected a nonempty object" in line for line in said), said)

    def run_check_updates(self, name, fault=None, prior=True, cli=False):
        case = self.root / name
        state = case / "state"
        state.mkdir(parents=True)
        updates = state / "updates.json"
        prior_bytes = json.dumps({"checked": 1, "sizes": [
            update_row(id="unrelated", config="other")
        ]}).encode()
        if prior:
            updates.write_bytes(prior_bytes)
        observations, said = [], []
        output = io.StringIO()
        notify = mock.Mock()
        patches = [mock.patch.object(X, "STATE", state), mock.patch.object(X, "UPDATES_FILE", updates),
                   mock.patch.object(X, "CATALOG", [])]
        if cli:
            patches += [mock.patch.object(X, "migrate_old_name", return_value=None)]
        owned = []
        if fault in ("before", "after", "cleanup"):
            real_replace = Path.replace

            def replace(path, target):
                path, target = Path(path), Path(target)
                if (target == updates and path.parent == state and
                        path.name.startswith(".updates.json.") and path.suffix == ".tmp"):
                    owned.append(path)
                    st = os.lstat(path)
                    observations.append({"kind": "replace", "path": str(path), "mode": stat.S_IMODE(st.st_mode),
                                         "payload": json.loads(path.read_bytes())})
                    if fault == "after":
                        real_replace(path, target)
                    raise OSError(f"simulated check-updates replace failure {fault}")
                return real_replace(path, target)
            patches.append(mock.patch.object(Path, "replace", new=replace))
        if fault == "cleanup":
            real_unlink = Path.unlink

            def unlink(path, *args, **kwargs):
                if owned and Path(path) == owned[-1]:
                    observations.append({"kind": "cleanup", "path": str(path)})
                    raise OSError("simulated check-updates cleanup failure")
                return real_unlink(path, *args, **kwargs)
            patches.append(mock.patch.object(Path, "unlink", new=unlink))
        if fault == "write":
            real_fdopen = X.os.fdopen

            def fdopen(fd, *args, **kwargs):
                try:
                    name = os.readlink(f"/proc/self/fd/{fd}")
                except OSError:
                    name = ""
                path = Path(name)
                if (path.parent == state and path.name.startswith(".updates.json.") and path.suffix == ".tmp"):
                    owned.append(path)
                    observations.append({"kind": "write", "path": str(path),
                                         "mode": stat.S_IMODE(os.fstat(fd).st_mode)})
                    raise OSError("simulated check-updates write failure")
                return real_fdopen(fd, *args, **kwargs)
            patches.append(mock.patch.object(X.os, "fdopen", new=fdopen))
        error, result = "", None
        try:
            for patch in patches:
                patch.start()
            try:
                with contextlib.redirect_stdout(output):
                    if cli:
                        result = X.main(["xeway", "updates"])
                    else:
                        result = X.check_updates(say=said.append)
            except Exception as ex:
                error = f"{type(ex).__name__}: {ex}"
        finally:
            for patch in reversed(patches):
                patch.stop()
        stored = None
        if updates.is_file() and not updates.is_symlink():
            stored = json.loads(updates.read_text())
        return {"result": result, "error": error, "said": said, "output": output.getvalue(),
                "rows": result if not cli else None, "updates": updates, "prior": prior_bytes if prior else None,
                "stored": stored, "observations": observations, "owned": owned, "notify": notify}

    def test_check_updates_fault_matrix_and_cli_status(self):
        for cli in (False, True):
            for fault in (None, "before", "after", "write", "cleanup"):
                with self.subTest(cli=cli, fault=fault):
                    r = self.run_check_updates(f"check-{cli}-{fault}", fault, cli=cli)
                    self.assertEqual(r["error"], "")
                    messages = r["output"] if cli else "\n".join(r["said"])
                    if fault is None:
                        if cli:
                            self.assertEqual(r["result"], 0)
                        else:
                            self.assertEqual(r["rows"], [])
                        self.assertTrue(r["updates"].is_file() and not r["updates"].is_symlink())
                        self.assertEqual(r["stored"]["sizes"], [])
                        continue
                    if cli:
                        self.assertEqual(r["result"], 1)
                        self.assertNotIn("no installed model from the Hub to check", r["output"])
                    else:
                        self.assertEqual(len(r["rows"]), 1)
                        row = r["rows"][0]
                        self.assertEqual(row["state"], "error")
                        self.assertEqual(row["record_path"], str(r["updates"]))
                        self.assertEqual(row["persistence"], "unknown" if fault == "after" else "not-written")
                        self.assertIn("simulated", row["error"])
                    self.assertIn(str(r["updates"]), messages)
                    self.assertIn("final RECORD persistence outcome", messages)
                    self.assertIn("UNKNOWN" if fault == "after" else "NOT-WRITTEN", messages)
                    self.assertNotIn("no fallback write was attempted\nno fallback write was attempted", messages)
                    self.assertEqual(len([o for o in r["observations"] if o["kind"] == "replace"]) +
                                     len([o for o in r["observations"] if o["kind"] == "write"]), 1)
                    for observation in r["observations"]:
                        if observation["kind"] in ("replace", "write"):
                            self.assertEqual(observation["mode"], 0o600)
                    if fault == "after":
                        self.assertEqual(r["stored"]["sizes"], [])     # complete fixture-side-effect oracle
                    elif r["prior"] is None:
                        self.assertFalse(r["updates"].exists())
                    else:
                        self.assertEqual(r["updates"].read_bytes(), r["prior"])
                    if fault == "cleanup":
                        self.assertTrue(r["owned"][-1].exists())
                        self.assertIn("cleanup", messages)


    def run_update(self, name, fault=None, fetch_result=None, prior=True, cli=False):
        case = self.root / name
        folder, state, packs = case / "model", case / "state", case / "packs"
        folder.mkdir(parents=True)
        state.mkdir()
        packs.mkdir()
        artifact = folder / "a.gguf"
        artifact.write_bytes(b"evil")
        updates = state / "updates.json"
        prior_bytes = json.dumps({"checked": 1, "sizes": [
            update_row(id="unrelated", config="other")
        ]}).encode()
        if prior:
            updates.write_bytes(prior_bytes)
        good_pin = sha(b"good")
        old_pin = sha(b"evil")
        e = {"family": "generic", "title": "Generic", "repo": "org/repo"}
        t = {"label": "Q4", "id": "cfg", "config": "cfg", "dir": folder,
             "pack": None, "drafter_pack": None, "drafter": None}
        changed = [{"name": "a.gguf", "repo": "org/repo", "path": "a.gguf", "size": 4,
                    "hub": good_pin, "local": old_pin}]

        def result_row(state_, changed_=None):
            return {"family": "generic", "label": "Q4", "id": "cfg", "config": "cfg", "dir": "",
                    "state": state_, "changed": changed_ or [], "unknown": [], "errors": []}

        def check_size(_e, _t, hash_now=False):
            return result_row("update", changed) if hash_now else result_row("current")

        armed = []
        def fetch(_e, _t, say=print, progress=None):
            artifact.write_bytes(b"good")
            X.source_note(folder, artifact.name, good_pin)
            armed.append(True)
            return fetch_result

        observations, events, said = [], [], []
        output = io.StringIO()
        notify = mock.Mock()
        patches = [mock.patch.object(X, "STATE", state), mock.patch.object(X, "UPDATES_FILE", updates),
                   mock.patch.object(X, "PACKS_DIR", packs), mock.patch.object(X, "models", return_value=[]),
                   mock.patch.object(X, "hf_sizes", return_value=[t]),
                   mock.patch.object(X, "check_size", side_effect=check_size),
                   mock.patch.object(X, "fetch", side_effect=fetch)]
        if cli:
            patches += [mock.patch.object(X, "migrate_old_name", return_value=None),
                        mock.patch.object(X, "size_of_config", return_value=(e, t)),
                        mock.patch.object(X, "notify", notify)]
        owned = []
        if fault in ("before", "after", "cleanup"):
            real_replace = Path.replace

            def replace(path, target):
                path, target = Path(path), Path(target)
                if (target == updates and path.parent == state and
                        path.name.startswith(".updates.json.") and path.suffix == ".tmp"):
                    owned.append(path)
                    st = os.lstat(path)
                    payload = json.loads(path.read_bytes())
                    observations.append({"kind": "replace", "path": str(path), "mode": stat.S_IMODE(st.st_mode),
                                         "payload": payload})
                    events.append("owned-temp-ready")
                    if fault == "after":
                        real_replace(path, target)
                        events.append("replace-side-effect")
                    events.append("replace-error")
                    raise OSError(f"simulated update replace failure {fault}")
                return real_replace(path, target)
            patches.append(mock.patch.object(Path, "replace", new=replace))
        if fault == "cleanup":
            real_unlink = Path.unlink

            def unlink(path, *args, **kwargs):
                if owned and Path(path) == owned[-1]:
                    events.append("cleanup-error")
                    observations.append({"kind": "cleanup", "path": str(path)})
                    raise OSError("simulated update cleanup failure")
                return real_unlink(path, *args, **kwargs)
            patches.append(mock.patch.object(Path, "unlink", new=unlink))
        if fault == "write":
            real_fdopen = X.os.fdopen

            def fdopen(fd, *args, **kwargs):
                try:
                    name = os.readlink(f"/proc/self/fd/{fd}")
                except OSError:
                    name = ""
                path = Path(name)
                if (armed and path.parent == state and path.name.startswith(".updates.json.") and
                        path.suffix == ".tmp"):
                    owned.append(path)
                    observations.append({"kind": "write", "path": str(path),
                                         "mode": stat.S_IMODE(os.fstat(fd).st_mode)})
                    events.append("write-error")
                    raise OSError("simulated update write failure")
                return real_fdopen(fd, *args, **kwargs)
            patches.append(mock.patch.object(X.os, "fdopen", new=fdopen))
        error, result = "", None
        try:
            for patch in patches:
                patch.start()
            try:
                with contextlib.redirect_stdout(output):
                    if cli:
                        result = X.main(["xeway", "update", "cfg", "--yes"])
                    else:
                        result = X.update_size(e, t, say=said.append)
            except Exception as ex:
                error = f"{type(ex).__name__}: {ex}"
        finally:
            for patch in reversed(patches):
                patch.stop()
        stored = None
        if updates.is_file() and not updates.is_symlink():
            stored = json.loads(updates.read_text())
        asides = list(folder.glob(".aside-*"))
        return {"result": result, "error": error, "said": said, "output": output.getvalue(),
                "artifact": artifact, "updates": updates, "prior": prior_bytes if prior else None,
                "stored": stored, "observations": observations, "events": events, "owned": owned,
                "asides": asides, "notify": notify}

    def test_update_size_final_persistence_matrix_and_cli_notifications(self):
        for cli in (False, True):
            for fetch_result in (None, "cfg"):
                for fault in (None, "before", "after", "write", "cleanup"):
                    with self.subTest(cli=cli, fetch_result=fetch_result, fault=fault):
                        r = self.run_update(f"update-{cli}-{fetch_result}-{fault}", fault, fetch_result, cli=cli)
                        self.assertEqual(r["error"], "")
                        self.assertEqual(r["artifact"].read_bytes(), b"good")
                        self.assertEqual(len(r["asides"]), 1)
                        self.assertEqual((r["asides"][0] / "a.gguf").read_bytes(), b"evil")
                        messages = r["output"] if cli else "\n".join(r["said"])
                        if fault is None:
                            current = next(row for row in r["stored"]["sizes"] if row["id"] == "cfg")
                            self.assertEqual(current["state"], "current")
                            self.assertIn("unrelated", {row["id"] for row in r["stored"]["sizes"]})
                            if fetch_result is None:
                                self.assertEqual(r["result"], 1 if cli else False)
                                self.assertIn("no rollback is implied", messages)
                                self.assertIn("final content state current", messages)
                            else:
                                self.assertEqual(r["result"], 0 if cli else True)
                                self.assertIn("up to date with the Hub", messages)
                            continue

                        self.assertEqual(r["result"], 1 if cli else False)
                        self.assertIn("final content state current", messages)
                        self.assertIn("no rollback is implied", messages)
                        self.assertIn("final RECORD persistence", messages)
                        self.assertIn(str(r["updates"]), messages)
                        self.assertNotIn("up to date with the Hub", messages)
                        if fault == "after":
                            self.assertIn("outcome UNKNOWN", messages)
                            self.assertNotIn("FAILED/NOT-WRITTEN", messages)
                            self.assertIn("replace-side-effect", r["events"])
                            self.assertLess(r["events"].index("replace-side-effect"), r["events"].index("replace-error"))
                            current = next(row for row in r["stored"]["sizes"] if row["id"] == "cfg")
                            self.assertEqual(current["state"], "current")  # fixture oracle, not product success proof
                            self.assertIn("unrelated", {row["id"] for row in r["stored"]["sizes"]})
                        else:
                            self.assertIn("FAILED/NOT-WRITTEN", messages)
                            self.assertNotIn("outcome UNKNOWN", messages)
                            if r["prior"] is None:
                                self.assertFalse(r["updates"].exists())
                            else:
                                self.assertEqual(r["updates"].read_bytes(), r["prior"])
                        if cli:
                            body, ok = r["notify"].call_args.args
                            self.assertFalse(ok)
                            self.assertNotIn("updated", body)
                            self.assertIn("final RECORD persistence", body)
                        self.assertEqual(len([o for o in r["observations"]
                                              if o["kind"] in ("replace", "write")]), 1)
                        for observation in r["observations"]:
                            if observation["kind"] in ("replace", "write"):
                                self.assertEqual(observation["mode"], 0o600)
                            if observation["kind"] == "replace":
                                rows = observation["payload"]["sizes"]
                                self.assertIn("unrelated", {row["id"] for row in rows})
                                self.assertEqual(next(row for row in rows if row["id"] == "cfg")["state"], "current")
                        if fault == "cleanup":
                            self.assertTrue(r["owned"][-1].exists())
                            self.assertIn("cleanup", messages)


    def raw_tokenizer(self, name):
        tok = self.root / name
        tok.mkdir()
        (tok / "chat_template.jinja").write_text("{%- set HYTK = ':6124c78e' %}\n", encoding="utf-8")
        (tok / "vocab.json").write_text(json.dumps({"<think:6124c78e>": 3, "hello": 13}), encoding="utf-8")
        return tok

    def test_tokenizer_suffix_record_rejects_aliases_and_owned_write_faults(self):
        e = {"repo": "org/repo", "revision": "rev", "tokenizer_suffix": ":6124c78e"}
        t = {"tier": "Q4"}
        tok = self.raw_tokenizer("tokenizer-control")
        target = self.root / "user-target.bin"
        target.write_bytes(b"USER-TARGET")
        fixed = tok / "vocab.json.tmp"
        fixed.symlink_to(target)
        self.assertIsNone(X.normalize_hy4_tokenizer(e, t, tok))
        self.assertEqual(target.read_bytes(), b"USER-TARGET")
        self.assertTrue(fixed.is_symlink())
        record_path = tok / X.HY4_SUFFIX_FILE
        self.assertTrue(record_path.is_file() and not record_path.is_symlink())
        before = tuple(path.read_bytes() for path in
                       (tok / "vocab.json", tok / "chat_template.jinja", record_path))
        self.assertIsNone(X.normalize_hy4_tokenizer(e, t, tok))     # valid regular/idempotent control
        self.assertEqual(before, tuple(path.read_bytes() for path in
                                      (tok / "vocab.json", tok / "chat_template.jinja", record_path)))

        record_target = self.root / "record-target.json"
        record_target.write_bytes(b"RECORD-TARGET")
        record_path.unlink()
        record_path.symlink_to(record_target)
        error = X.normalize_hy4_tokenizer(e, t, tok)
        self.assertIn("unsafe local record", error)
        self.assertEqual(record_target.read_bytes(), b"RECORD-TARGET")
        self.assertTrue(record_path.is_symlink())

        for after in (False, True):
            with self.subTest(after=after):
                tok = self.raw_tokenizer(f"tokenizer-write-{after}")
                record_path = tok / X.HY4_SUFFIX_FILE
                fixed = tok / f"{X.HY4_SUFFIX_FILE}.tmp"
                fixed.symlink_to(target)
                owned, events = [], []
                real_replace = Path.replace

                def replace(path, target_):
                    path, target_ = Path(path), Path(target_)
                    if (target_ == record_path and path.parent == tok and
                            path.name.startswith(f".{X.HY4_SUFFIX_FILE}.") and path.suffix == ".tmp"):
                        owned.append(path)
                        events.append("owned-temp-ready")
                        self.assertEqual(stat.S_IMODE(os.lstat(path).st_mode), 0o600)
                        self.assertTrue(json.loads(path.read_bytes())["normalized"])
                        if after:
                            real_replace(path, target_)
                            events.append("replace-side-effect")
                        events.append("replace-error")
                        raise OSError("simulated tokenizer record replace failure")
                    return real_replace(path, target_)

                with mock.patch.object(Path, "replace", new=replace):
                    error = X.normalize_hy4_tokenizer(e, t, tok)
                self.assertIn("states are unknown", error)
                self.assertIn("no fallback write was attempted", error)
                self.assertEqual(target.read_bytes(), b"USER-TARGET")
                self.assertTrue(fixed.is_symlink())
                self.assertEqual(len(owned), 1)
                if after:
                    self.assertEqual(events, ["owned-temp-ready", "replace-side-effect", "replace-error"])
                    self.assertTrue(json.loads(record_path.read_text())["normalized"])  # fixture oracle only
                else:
                    self.assertEqual(events, ["owned-temp-ready", "replace-error"])
                    self.assertFalse(record_path.exists())


class R8PlanningSafety(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.root = Path(self.tmp.name)
        self.folder = self.root / "model"
        self.folder.mkdir()
        self.good = b"good"
        self.pin = sha(self.good)
        self.e = {"family": "generic", "title": "Generic", "repo": "org/repo"}
        self.x = {"path": "a.gguf", "name": "a.gguf", "size": 4, "sha256": self.pin}
        self.t = {"label": "Q4", "tier": "Q4", "sub": "", "id": "cfg", "config": None,
                  "dir": self.folder, "files": [self.x], "parts": [], "pack": None,
                  "drafter": None, "drafter_pack": None, "installed": True}
        self.names = ("CATALOG", "MODELS_DIR", "STATE", "UPDATES_FILE")
        self.keep = {name: getattr(X, name) for name in self.names}
        X.MODELS_DIR = self.root / "models"
        X.STATE = self.root / "state"
        X.STATE.mkdir()
        X.UPDATES_FILE = X.STATE / "updates.json"

    def tearDown(self):
        for name, value in self.keep.items():
            setattr(X, name, value)
        self.tmp.cleanup()

    def plan(self, e=None, t=None, sizes=None, patches=()):
        e, t = e or self.e, t or self.t
        with mock.patch.object(X, "hf_sizes", return_value=sizes or []), \
                mock.patch.object(X, "recorded_copy", return_value=None):
            for patch in patches:
                patch.start()
            try:
                return X.fetch_plan(e, t)
            finally:
                for patch in reversed(patches):
                    patch.stop()

    def lstat_fault(self, path):
        real_lstat = X.os.lstat

        def lstat(candidate):
            if Path(candidate) == path:
                raise PermissionError(f"simulated planning stat failure for {path}")
            return real_lstat(candidate)
        return mock.patch.object(X.os, "lstat", new=lstat)

    def test_destination_stat_fault_and_valid_controls(self):
        dst = self.folder / "a.gguf"
        plan = self.plan()
        self.assertNotIn("error", plan)
        self.assertEqual([row["dst"] for row in plan["get"]], [dst])
        dst.write_bytes(self.good)
        plan = self.plan()
        self.assertNotIn("error", plan)
        self.assertEqual(plan["get"], [])
        dst.write_bytes(b"evil")
        plan = self.plan()
        self.assertNotIn("error", plan)
        self.assertEqual([row["dst"] for row in plan["get"]], [dst])

        plan = self.plan(patches=[self.lstat_fault(dst)])
        self.assertEqual(plan["get"], [])
        self.assertEqual(plan["link"], {})
        self.assertIn("simulated planning stat failure", plan["error"])
        self.assertIn(str(dst), plan["error"])
        self.assertIn("no download or link was scheduled", plan["error"])

    def test_candidate_part_resume_and_auxiliary_stat_faults(self):
        target = dict(self.t, label="target", dir=self.root / "target")
        other = dict(self.t, label="other", dir=self.root / "other")
        candidate = other["dir"] / "a.gguf"
        candidate.parent.mkdir()
        candidate.write_bytes(self.good)
        plan = self.plan(t=target, sizes=[target, other])
        self.assertNotIn("error", plan)
        self.assertEqual(plan["link"].get("a.gguf"), candidate)
        plan = self.plan(t=target, sizes=[target, other], patches=[self.lstat_fault(candidate)])
        self.assertIn("simulated planning stat failure", plan["error"])
        self.assertEqual(plan["get"], [])

        part = self.folder / "tokenizer.json"
        with_parts = dict(self.t, files=[], parts=[("org/repo", "tokenizer.json", 4, self.pin, part)])
        plan = self.plan(t=with_parts)
        self.assertNotIn("error", plan)
        self.assertEqual([row["dst"] for row in plan["get"]], [part])
        plan = self.plan(t=with_parts, patches=[self.lstat_fault(part)])
        self.assertIn("simulated planning stat failure", plan["error"])
        self.assertEqual(plan["get"], [])

        partial = self.folder / "a.gguf.part"
        partial.write_bytes(b"go")
        plan = self.plan()
        self.assertNotIn("error", plan)
        self.assertEqual(plan["bytes"], 2)
        plan = self.plan(patches=[self.lstat_fault(partial)])
        self.assertIn("simulated planning stat failure", plan["error"])
        self.assertEqual(plan["get"], [])
        partial.unlink()
        partial.symlink_to(self.folder / "a.gguf")
        plan = self.plan()
        self.assertIn("unsafe partial download", plan["error"])
        self.assertEqual(plan["get"], [])

        auxiliary = self.folder / "mm.gguf"
        e = dict(self.e, mmproj={"repo": "org/repo", "path": "mm.gguf", "size": 4, "sha256": self.pin},
                 pin={"mm.gguf": (4, self.pin)})
        t = dict(self.t, files=[])
        hub_record = [{"path": "mm.gguf", "size": 4, "lfs": {"oid": self.pin}}]
        with mock.patch.object(X, "hf_files", return_value=hub_record):
            plan = self.plan(e=e, t=t)
            self.assertNotIn("error", plan)
            self.assertEqual([row["dst"] for row in plan["get"]], [auxiliary])
            plan = self.plan(e=e, t=t, patches=[self.lstat_fault(auxiliary)])
            self.assertIn("simulated planning stat failure", plan["error"])
            self.assertEqual(plan["get"], [])

    def test_plan_errors_are_contained_by_fetch_and_cli_get(self):
        error_plan = {"link": {}, "get": [], "bytes": 0, "warnings": [], "error": "simulated plan state error"}
        said = []
        with mock.patch.object(X, "capability_error", return_value=""), \
                mock.patch.object(X, "fetch_plan", return_value=error_plan):
            self.assertIsNone(X.fetch(self.e, self.t, say=said.append))
        self.assertTrue(any("simulated plan state error" in line for line in said), said)

        output = io.StringIO()
        with mock.patch.object(X, "migrate_old_name", return_value=None), \
                mock.patch.object(X, "CATALOG", [self.e]), mock.patch.object(X, "hf_sizes", return_value=[self.t]), \
                mock.patch.object(X, "fetch_plan", return_value=error_plan), \
                contextlib.redirect_stdout(output):
            rc = X.main(["xeway", "get", "generic", "Q4", "--yes"])
        self.assertEqual(rc, 1)
        self.assertIn("simulated plan state error", output.getvalue())
        self.assertNotIn("GB to download", output.getvalue())

    def test_check_size_and_hash_now_stat_failures_are_unknown_not_current(self):
        dst = self.folder / "a.gguf"
        dst.write_bytes(self.good)
        x = {"repo": "org/repo", "path": "a.gguf", "dst": dst, "size": 4,
             "sha256": self.pin, "pin_required": True, "main_file": True}
        with mock.patch.object(X, "hub_files_of", return_value=[x]), self.lstat_fault(dst):
            result = X.check_size(self.e, self.t)
        self.assertEqual(result["state"], "unknown")
        self.assertIn("a.gguf", result["unknown"])
        self.assertIn("simulated planning stat failure", result["errors"][0]["error"])

        said = []
        with mock.patch.object(X, "CATALOG", [self.e]), mock.patch.object(X, "hf_sizes", return_value=[self.t]), \
                mock.patch.object(X, "hub_files_of", return_value=[x]), self.lstat_fault(dst):
            rows = X.check_updates(hash_now=True, say=said.append)
        self.assertEqual(rows[0]["state"], "unknown")
        self.assertIn("simulated planning stat failure", rows[0]["errors"][0]["error"])
        self.assertTrue(any("cannot check its files" in line for line in said), said)


    def test_update_pack_and_halves_stat_faults_are_contained(self):
        for kind in ("pack", "halves"):
            with self.subTest(kind=kind):
                case = self.root / f"aside-{kind}"
                folder, state, packs = case / "model", case / "state", case / "packs"
                folder.mkdir(parents=True)
                state.mkdir()
                packs.mkdir()
                artifact = folder / "a.gguf"
                artifact.write_bytes(b"evil")
                pack = packs / "pack"
                pack.mkdir()
                e = {"family": "generic", "repo": "org/repo"}
                t = {"label": "Q4", "id": "cfg", "config": "cfg", "dir": folder,
                     "pack": pack if kind == "pack" else None, "drafter_pack": None, "drafter": None}
                changed = [{"name": "a.gguf", "repo": "org/repo", "path": "a.gguf", "size": 4,
                            "hub": sha(b"good"), "local": sha(b"evil")}]

                def check_size(_e, _t, hash_now=False):
                    return {"family": "generic", "label": "Q4", "id": "cfg", "config": "cfg", "dir": "",
                            "state": "update" if hash_now else "current", "changed": changed if hash_now else [],
                            "unknown": [], "errors": []}

                user = {"id": "cfg", "cfg": {"args": ["--native", str(artifact)]}}
                native = folder / "half.gguf"
                if kind == "halves":
                    e["geometry"] = "qwen4_35b_a3b"
                fault_path = pack if kind == "pack" else native
                real_lstat = X.os.lstat

                def lstat(path):
                    if Path(path) == fault_path:
                        raise PermissionError(f"simulated {kind} aside stat failure")
                    return real_lstat(path)

                said = []
                fetch = mock.Mock()
                patches = [mock.patch.object(X, "STATE", state), mock.patch.object(X, "UPDATES_FILE", state / "updates.json"),
                           mock.patch.object(X, "PACKS_DIR", packs),
                           mock.patch.object(X, "models", return_value=[user] if kind == "halves" else []),
                           mock.patch.object(X, "running", return_value=None),
                           mock.patch.object(X, "undo_layout", side_effect=lambda cfg: cfg),
                           mock.patch.object(X, "tp_halves", return_value={"native": [str(native)], "pack": []}),
                           mock.patch.object(X, "hf_sizes", return_value=[t]),
                           mock.patch.object(X, "check_size", side_effect=check_size),
                           mock.patch.object(X, "fetch", fetch), mock.patch.object(X.os, "lstat", new=lstat)]
                try:
                    for patch in patches:
                        patch.start()
                    result = X.update_size(e, t, say=said.append)
                finally:
                    for patch in reversed(patches):
                        patch.stop()
                self.assertFalse(result)
                fetch.assert_not_called()
                self.assertTrue(any(f"simulated {kind} aside stat failure" in line and
                                    "final content state and final RECORD persistence outcome are UNKNOWN" in line and
                                    "no rollback is implied" in line for line in said), said)
                asides = list(folder.glob(".aside-*"))
                self.assertEqual(len(asides), 1)
                self.assertEqual((asides[0] / "a.gguf").read_bytes(), b"evil")

    def test_installed_state_faults_are_visible_to_check_updates_and_cli(self):
        models_root = self.root / "installed-models"
        model_dir = models_root / "model-Q4"
        model_dir.mkdir(parents=True)
        artifact = model_dir / "Q4-00001-of-00001.gguf"
        artifact.write_bytes(self.good)
        e = {"family": "generic", "title": "Generic", "repo": "org/repo", "ple": 0,
             "pattern": r"^Q4/(?P<tier>Q4)-(?P<i>[0-9]{5})-of-(?P<n>[0-9]{5})\.gguf$",
             "dir": "model-{tier}", "pack": "", "id": "cfg-{tier}"}
        hub = [{"path": "Q4/Q4-00001-of-00001.gguf", "size": 4, "lfs": {"oid": self.pin}}]

        def enter_common(stack):
            for patch in (mock.patch.object(X, "MODELS_DIR", models_root),
                          mock.patch.object(X, "PACKS_DIR", self.root / "installed-packs"),
                          mock.patch.object(X, "hf_files", return_value=hub),
                          mock.patch.object(X, "models", return_value=[])):
                stack.enter_context(patch)

        with contextlib.ExitStack() as stack:
            enter_common(stack)
            self.assertTrue(X.hf_sizes(e)[0]["installed"])
        artifact.unlink()
        with contextlib.ExitStack() as stack:
            enter_common(stack)
            self.assertFalse(X.hf_sizes(e)[0]["installed"])
        target = self.root / "installed-target.gguf"
        target.write_bytes(self.good)
        artifact.symlink_to(target)
        with contextlib.ExitStack() as stack:
            enter_common(stack)
            self.assertTrue(X.hf_sizes(e)[0]["installed"])
        target.unlink()
        with contextlib.ExitStack() as stack:
            enter_common(stack)
            with self.assertRaisesRegex(X.ArtifactStateError, "no readable regular-file target"):
                X.hf_sizes(e)
        artifact.unlink()
        artifact.write_bytes(b"x")
        with contextlib.ExitStack() as stack:
            enter_common(stack)
            self.assertFalse(X.hf_sizes(e)[0]["installed"])
        artifact.write_bytes(self.good)
        with contextlib.ExitStack() as stack:
            enter_common(stack)
            stack.enter_context(self.lstat_fault(artifact))
            with self.assertRaisesRegex(X.ArtifactStateError, "could not inspect local artifact"):
                X.hf_sizes(e)

        said = []
        with contextlib.ExitStack() as stack:
            enter_common(stack)
            stack.enter_context(mock.patch.object(X, "CATALOG", [e]))
            check = stack.enter_context(mock.patch.object(X, "check_size",
                                                          side_effect=AssertionError("content check after state failure")))
            stack.enter_context(self.lstat_fault(artifact))
            rows = X.check_updates(say=said.append)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["state"], "error")
        self.assertIn("cannot inspect installed local state", rows[0]["error"])
        self.assertIn(str(artifact), rows[0]["error"])
        check.assert_not_called()
        self.assertTrue(any("cannot inspect installed local state" in line for line in said), said)
        self.assertEqual(X.known_updates()["sizes"][0]["state"], "error")

        output = io.StringIO()
        with contextlib.ExitStack() as stack:
            enter_common(stack)
            stack.enter_context(mock.patch.object(X, "CATALOG", [e]))
            stack.enter_context(mock.patch.object(X, "migrate_old_name", return_value=None))
            stack.enter_context(self.lstat_fault(artifact))
            with contextlib.redirect_stdout(output):
                rc = X.main(["xeway", "updates"])
        self.assertEqual(rc, 1)
        self.assertIn("cannot inspect installed local state", output.getvalue())
        self.assertIn("simulated planning stat failure", output.getvalue())
        self.assertNotIn("no installed model from the Hub to check", output.getvalue())

        m = {"id": "cfg", "error": None, "cfg": {"args": ["--native", str(artifact)]}}
        with mock.patch.object(X, "config_capability_error", return_value=""), \
                mock.patch.object(X, "family_of", return_value=e), \
                mock.patch.object(X, "undo_layout", side_effect=lambda cfg: cfg), \
                mock.patch.object(X, "hf_sizes", side_effect=X.ArtifactStateError("simulated installed state")):
            with self.assertRaisesRegex(X.ArtifactStateError, "simulated installed state"):
                X.size_of_config(m)
        output = io.StringIO()
        with mock.patch.object(X, "models", return_value=[m]), \
                mock.patch.object(X, "size_of_config",
                                  side_effect=X.ArtifactStateError("simulated installed state")), \
                mock.patch.object(X, "migrate_old_name", return_value=None), \
                contextlib.redirect_stdout(output):
            rc = X.main(["xeway", "update", "cfg", "--yes"])
        self.assertEqual(rc, 1)
        self.assertIn("could not inspect installed local state", output.getvalue())
        self.assertNotIn("no installed Hub model", output.getvalue())

    def test_model_need_and_vision_stat_faults_are_not_absent(self):
        artifact = self.folder / "model-00001-of-00001.gguf"
        artifact.write_bytes(self.good)
        e = {"memory_unknown": True, "ple": 0, "arch": "test"}
        m = {"id": "cfg", "cfg": {"args": ["--native", str(artifact)]}}
        with mock.patch.object(X, "family_of", return_value=e), \
                mock.patch.object(X, "all_cards_cfg", side_effect=lambda cfg: cfg), \
                mock.patch.object(X, "gpus_of", return_value=1), \
                mock.patch.object(X, "ple_bytes", return_value=0):
            self.assertEqual(X.model_need(m)["download"], 4)
            with self.lstat_fault(artifact):
                with self.assertRaisesRegex(X.ArtifactStateError, "could not inspect local artifact"):
                    X.model_need(m)
        cfg = {"exe": str(self.root / "release" / "engine" / "strata")}
        with mock.patch.object(X, "vision_exe", return_value=None):
            self.assertIsNone(X.vision_reader({"vision": True}, artifact, cfg, artifact))
            with self.lstat_fault(artifact):
                with self.assertRaisesRegex(X.ArtifactStateError, "could not inspect local artifact"):
                    X.vision_reader({"vision": True}, artifact, cfg, artifact)

        failure = X.ArtifactStateError("simulated model need state")
        start_model = {"id": "cfg", "cfg": {"exe": "/release/engine/strata",
                                           "args": ["--native", str(artifact)]}}
        keep = {"id": "other", "port": 32124, "cards": ["other-card"],
                "config": str(self.root / "missing.json"), "engines": []}
        with mock.patch.object(X, "config_capability_error", return_value=""), \
                mock.patch.object(X, "servers", return_value=[keep]), \
                mock.patch.object(X, "cards_of", return_value=["card"]), \
                mock.patch.object(X, "card_error", return_value=""), \
                mock.patch.object(X, "router_settings", return_value={"on": False}), \
                mock.patch.object(X, "serve_port", return_value=32123), \
                mock.patch.object(X, "port_busy", return_value=False), \
                mock.patch.object(X, "orphans", return_value=[]), \
                mock.patch.object(X, "tp_fit", side_effect=ValueError("no tensor fit")), \
                mock.patch.object(X, "answering", return_value=True), \
                mock.patch.object(X, "model_need", side_effect=failure), \
                mock.patch.object(X, "start_ram") as ram:
            plan = X.start_plan(start_model)
        self.assertIn("could not inspect local artifact state for RAM planning", plan["error"])
        self.assertIn("simulated model need state", plan["error"])
        ram.assert_not_called()

        output = io.StringIO()
        with mock.patch.object(X, "models", return_value=[start_model]), \
                mock.patch.object(X, "model_need", side_effect=failure), \
                mock.patch.object(X, "host_memory", return_value={}), \
                mock.patch.object(X, "migrate_old_name", return_value=None), \
                contextlib.redirect_stdout(output):
            rc = X.main(["xeway", "recommend", "cfg"])
        self.assertEqual(rc, 1)
        self.assertIn("could not inspect local artifact state for a recommendation", output.getvalue())

        with mock.patch.object(X, "undo_layout", side_effect=lambda cfg: cfg), \
                mock.patch.object(X, "family_of", return_value=None), \
                mock.patch.object(X, "layout_style", return_value="any"), \
                mock.patch.object(X, "_layout_cards", return_value=(["c0", "c1"], ["c0", "c1"])), \
                mock.patch.object(X, "tp_missing", return_value=[]), \
                mock.patch.object(X, "tp_halves", return_value={}), \
                mock.patch.object(X, "model_need", side_effect=failure):
            with self.assertRaisesRegex(ValueError, "tensor budget"):
                X.layout_cfg({"args": [], "exe": "/release/engine/strata", "xeway": {}},
                             "tensor", cards=["c0", "c1"])

    def test_make_tp_halves_pack_stat_faults_and_valid_control(self):
        case = self.root / "halves-pack-state"
        case.mkdir()
        native = case / "model-00001-of-00002.gguf"
        native.write_bytes(self.good)
        packs = [case / "pack0", case / "pack1"]
        for pack in packs:
            pack.mkdir()
            (pack / "native_experts.txt").write_text("marker")
        h = {"native": [str(native)], "pack": [str(pack) for pack in packs], "mtp": [None, None]}
        e = {"pack_args": []}
        m = {"id": "cfg", "cfg": {"args": ["--native", str(native), "--pack", str(case / "pack")]}}

        def enter_common(stack):
            for patch in (mock.patch.object(X, "undo_layout", side_effect=lambda cfg: cfg),
                          mock.patch.object(X, "family_of", return_value=e),
                          mock.patch.object(X, "tp_family", return_value=True),
                          mock.patch.object(X, "release_of", return_value=case / "release"),
                          mock.patch.object(X, "tp_halves", return_value=h)):
                stack.enter_context(patch)

        with contextlib.ExitStack() as stack:
            enter_common(stack)
            run = stack.enter_context(mock.patch.object(X.subprocess, "run"))
            popen = stack.enter_context(mock.patch.object(X.subprocess, "Popen"))
            self.assertTrue(X.make_tp_halves(m, say=lambda _s: None))
            run.assert_not_called()
            popen.assert_not_called()
        for kind, fault_path in (("native", native), ("pack", packs[0] / "native_experts.txt")):
            with self.subTest(kind=kind), contextlib.ExitStack() as stack:
                enter_common(stack)
                run = stack.enter_context(mock.patch.object(X.subprocess, "run"))
                popen = stack.enter_context(mock.patch.object(X.subprocess, "Popen"))
                stack.enter_context(self.lstat_fault(fault_path))
                with self.assertRaisesRegex(X.ArtifactStateError, "could not inspect local artifact"):
                    X.make_tp_halves(m, say=lambda _s: None)
                run.assert_not_called()
                popen.assert_not_called()

    def test_make_tp_halves_progress_stat_fault_stops_the_child(self):
        case = self.root / "halves-progress-state"
        case.mkdir()
        native = case / "model-00001-of-00002.gguf"
        native.write_bytes(self.good)
        h = {"native": [str(case / "tp2-r0" / "half0.gguf"), str(case / "tp2-r1" / "half1.gguf")],
             "pack": [str(case / "pack0"), str(case / "pack1")], "mtp": [None, None]}
        e = {"pack_args": []}
        m = {"id": "cfg", "cfg": {"args": ["--native", str(native), "--pack", str(case / "pack")]}}
        events = []

        class FakeProcess:
            returncode = None

            def poll(self):
                return None

            def terminate(self):
                events.append("terminate")
                self.returncode = 0

            def wait(self, timeout=None):
                events.append("wait")
                return 0

        fake = FakeProcess()
        with contextlib.ExitStack() as stack:
            for patch in (mock.patch.object(X, "undo_layout", side_effect=lambda cfg: cfg),
                          mock.patch.object(X, "family_of", return_value=e),
                          mock.patch.object(X, "tp_family", return_value=True),
                          mock.patch.object(X, "release_of", return_value=case / "release"),
                          mock.patch.object(X, "tp_halves", return_value=h),
                          mock.patch.object(X.shutil, "disk_usage", return_value=mock.Mock(free=10 ** 12)),
                          mock.patch.object(X.subprocess, "Popen", return_value=fake)):
                stack.enter_context(patch)
            stack.enter_context(self.lstat_fault(case / "tp2-r0"))
            with self.assertRaisesRegex(ValueError, "the child was stopped"):
                X.make_tp_halves(m, say=lambda _s: None)
        self.assertEqual(events, ["terminate", "wait"])


class Ready(unittest.TestCase):
    def test_a_server_with_a_key_is_seen_to_be_ready(self):
        keep = X.http_json

        def http_json(path, port, timeout=2.0, key=None):
            return (200, {"data": [{"status": "loaded"}]}) if key == "k" else (401, None)
        X.http_json = http_json
        try:
            self.assertFalse(X.loaded(1))
            self.assertTrue(X.loaded(1, X.config_key({"api_key": "k"})))
            self.assertTrue(X.answering(1))                 # up, with a key this tool does not have
        finally:
            X.http_json = keep

    def test_a_config_without_an_engine_is_refused_in_words(self):
        for cfg in ({"args": []}, {"exe": "/r/engine/xestrata", "args": None}):
            self.assertIn("names no engine", X.start_plan({"id": "m", "cfg": cfg})["error"])


class Presets(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.keep, X.PRESETS = X.PRESETS, Path(self.tmp.name)

    def tearDown(self):
        X.PRESETS = self.keep
        self.tmp.cleanup()

    def test_values_of_the_wrong_kind_make_it_unreadable_not_a_crash(self):
        good = {"model": "m", "context": 8192, "concurrency": 2}
        for name, p in (("good", good), ("text", {**good, "context": "128k"}), ("bool", {**good, "concurrency": True}),
                        ("alias", {**good, "aliases": "x"}), ("nomodel", {"context": 8192}), ("list", [1])):
            (X.PRESETS / f"{name}.json").write_text(json.dumps(p))
        bad = {p["name"]: bool(p.get("error")) for p in X.presets()}
        self.assertEqual(bad, {"good": False, "text": True, "bool": True, "alias": True, "nomodel": True, "list": True})

    def test_a_preset_keeps_the_kv_the_flags_and_that_there_is_a_key(self):
        cfg = {"exe": "/r/engine/xestrata", "args": ["--native", "/m/a.gguf", "--max-context", "8192", "--kv", "fp16"],
               "api_key": "secret", "xeway": {"extra_args": "--prefill 4096", "port": 32123}}
        p = X.preset_of({"id": "m", "cfg": cfg, "path": "/nonexistent/m.json"})
        self.assertEqual((p["kv"], p["extra_args"], p["api_key"]), ("fp16", "--prefill 4096", True))
        self.assertNotIn("secret", json.dumps(p))


if __name__ == "__main__":
    unittest.main()
