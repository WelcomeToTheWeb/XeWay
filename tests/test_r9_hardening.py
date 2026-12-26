"""R9 reader, consumer, planning, process, CLI, and config-destination regressions.

Run: python3 -m unittest discover -s tests -p 'test_r9_hardening.py' -v
Only the process tests spawn children: exact local Python programs, with finite waits,
a watchdog, finally reaping, and /proc absence checks.  No test uses the network.
"""
import contextlib
import copy
import hashlib
import importlib.machinery
import importlib.util
import io
import json
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.argv = ["xeway"]
_loader = importlib.machinery.SourceFileLoader("xeway_r9_hardening", str(ROOT / "xeway"))
_spec = importlib.util.spec_from_loader(_loader.name, _loader)
assert _spec is not None
X = importlib.util.module_from_spec(_spec)
_loader.exec_module(X)
GiB = X.GiB


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def update_row(**fields) -> dict:
    row = {"family": "generic", "label": "Q4", "id": "cfg", "config": "cfg", "dir": "",
           "state": "current", "changed": [], "unknown": [], "errors": []}
    row.update(fields)
    return row


class R9RowAndCli(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.root = Path(self.tmp.name)
        self.state = self.root / "state"
        self.state.mkdir()
        self.updates = self.state / "updates.json"
        self.patches = [mock.patch.object(X, "STATE", self.state),
                        mock.patch.object(X, "UPDATES_FILE", self.updates)]
        for patch in self.patches:
            patch.start()

    def tearDown(self):
        for patch in reversed(self.patches):
            patch.stop()
        self.tmp.cleanup()

    def write(self, rows):
        self.updates.write_text(json.dumps({"checked": 123, "sizes": rows}))

    def test_complete_row_shape_and_historical_controls(self):
        historical = update_row(state="update", changed=[{"name": "a.gguf", "date": "2026-01-01",
                                                          "title": "new"}])
        del historical["errors"]                    # the historical writer had no errors array
        self.write([historical])
        self.assertEqual(X.known_updates()["sizes"], [historical])
        self.assertIn("a.gguf", X.update_words(historical))

        failed = {"family": "generic", "label": "Q4", "id": "cfg", "config": "cfg", "state": "failed",
                  "changed": [], "unknown": [], "error": "offline"}       # direct failed rows omit dir/errors
        self.write([failed])
        self.assertEqual(X.known_updates()["sizes"][0]["state"], "failed")
        self.assertFalse(X.updates_words([failed])[1])
        nullable = update_row(config=None)
        self.write([nullable])
        self.assertIsNone(X.known_updates()["sizes"][0]["config"])
        self.assertIsNone(X.update_of("cfg"))

        mutants = []
        missing = update_row()
        del missing["family"]
        mutants.append(("missing-family", missing))
        mutants.append(("changed-container", update_row(changed="bad")))
        mutants.append(("changed-element", update_row(changed=[1])))
        mutants.append(("changed-name", update_row(changed=[{"date": "2026-01-01"}])))
        mutants.append(("unknown-container", update_row(unknown="bad")))
        mutants.append(("error-element", update_row(errors=[{"name": "a.gguf"}])))
        mutants.append(("config-type", update_row(config=[])))
        mutants.append(("date-type", update_row(changed=[{"name": "a.gguf", "date": 1}])))
        mutants.append(("state-type", update_row(state=False)))
        for name, mutant in mutants:
            with self.subTest(name=name):
                self.write([mutant])
                with self.assertRaises(ValueError):
                    X.known_updates()
                with self.assertRaises(ValueError):
                    X.update_words(mutant)
        self.updates.write_text(json.dumps({"checked": 123, "sizes": [1, update_row()]}))
        with self.assertRaises(ValueError):
            X.known_updates()
        partial, errors = X._known_updates_partial()
        self.assertEqual(len(partial["sizes"]), 1)
        self.assertIn("row 0", errors[0])

    def test_mixed_rows_preserve_report_but_actions_stay_strict(self):
        valid = update_row(id="good", config="good", state="update",
                           changed=[{"name": "a.gguf", "date": "2026-01-01", "title": "new"}])
        bad = update_row(id="bad", config="bad")
        del bad["family"]
        self.write([bad, valid])
        with self.assertRaises(ValueError):
            X.known_updates()
        with self.assertRaises(ValueError):
            X.update_of("good")
        partial, errors = X._known_updates_partial()
        self.assertEqual(partial["sizes"], [valid])
        self.assertIn(str(self.updates), errors[0])

        with mock.patch.object(X, "servers", return_value=[]), \
                mock.patch.object(X, "models", return_value=[]), \
                mock.patch.object(X, "router_settings", return_value={"on": False}):
            lines = X.status_lines(snaps=[], with_xpus=False)
        self.assertTrue(any(line.startswith("update: generic Q4:") and "a.gguf" in line for line in lines), lines)
        self.assertTrue(any(str(self.updates) in line and "missing family" in line and "unknown" in line
                            for line in lines), lines)
        words, well = X.updates_words([bad, valid])
        self.assertFalse(well)
        self.assertIn("good", words)
        self.assertIn("missing family", words)

        output = io.StringIO()
        with mock.patch.object(X, "migrate_old_name", return_value=None), \
                mock.patch.object(X, "snapshots", return_value=[]), mock.patch.object(X, "servers", return_value=[]), \
                mock.patch.object(X, "models", return_value=[]), \
                mock.patch.object(X, "router_settings", return_value={"on": False}), \
                mock.patch.object(X, "stages_of", return_value=[]), \
                mock.patch.object(X, "xpus", return_value=("mock", [])), contextlib.redirect_stdout(output):
            rc = X.main(["xeway", "status"])
        self.assertEqual(rc, 0)                       # binding C: the aggregate report was produced
        self.assertIn("update: generic Q4:", output.getvalue())
        self.assertIn("missing family", output.getvalue())
        self.assertNotIn("Traceback", output.getvalue())

        output = io.StringIO()
        with mock.patch.object(X, "migrate_old_name", return_value=None), \
                mock.patch.object(X, "check_updates", return_value=[bad, valid]), contextlib.redirect_stdout(output):
            rc = X.main(["xeway", "updates"])
        self.assertEqual(rc, 1)
        self.assertIn("good: UPDATE", output.getvalue())
        self.assertIn("ERROR - malformed update row", output.getvalue())

        e = {"family": "generic", "repo": "org/repo"}
        t = {"label": "Q4", "id": "good", "config": "good"}
        action = mock.Mock()
        output = io.StringIO()
        with mock.patch.object(X, "migrate_old_name", return_value=None), \
                mock.patch.object(X, "models", return_value=[{"id": "good"}]), \
                mock.patch.object(X, "size_of_config", return_value=(e, t)), \
                mock.patch.object(X, "check_size", return_value=bad), \
                mock.patch.object(X, "update_size", action), contextlib.redirect_stdout(output):
            rc = X.main(["xeway", "update", "good", "--yes"])
        self.assertEqual(rc, 1)
        self.assertIn("could not inspect its current content state", output.getvalue())
        action.assert_not_called()

    def test_sizes_exit_status_and_per_size_containment(self):
        host = {"cards": 1, "vram": 24 * GiB, "ram": 64 * GiB}
        e = {"family": "generic", "group": "g", "title": "Generic", "repo": "org/repo", "memory_unknown": True}
        output = io.StringIO()
        with mock.patch.object(X, "migrate_old_name", return_value=None), \
                mock.patch.object(X, "CATALOG", [e]), mock.patch.object(X, "host_memory", return_value=host), \
                mock.patch.object(X, "hf_sizes",
                                  side_effect=X.ArtifactStateError("simulated installed-state /tmp/artifact")), \
                contextlib.redirect_stdout(output):
            rc = X.main(["xeway", "sizes"])
        self.assertEqual(rc, 1)
        self.assertIn("simulated installed-state /tmp/artifact", output.getvalue())

        output = io.StringIO()
        with mock.patch.object(X, "migrate_old_name", return_value=None), \
                mock.patch.object(X, "CATALOG", [e]), mock.patch.object(X, "host_memory", return_value=host), \
                mock.patch.object(X, "hf_sizes", return_value=[]), contextlib.redirect_stdout(output):
            self.assertEqual(X.main(["xeway", "sizes"]), 0)

        e["memory_unknown"] = False
        t = {"label": "Q4", "resident": GiB, "download": GiB, "config": None, "installed": False}
        output = io.StringIO()
        with mock.patch.object(X, "migrate_old_name", return_value=None), \
                mock.patch.object(X, "CATALOG", [e]), mock.patch.object(X, "host_memory", return_value=host), \
                mock.patch.object(X, "hf_sizes", return_value=[t]), \
                mock.patch.object(X, "recommend", side_effect=ValueError("simulated recommendation state")), \
                contextlib.redirect_stdout(output):
            rc = X.main(["xeway", "sizes"])
        self.assertEqual(rc, 1)
        self.assertIn("Q4: cannot inspect this size", output.getvalue())
        self.assertIn("simulated recommendation state", output.getvalue())

        output = io.StringIO()
        with mock.patch.object(X, "migrate_old_name", return_value=None), \
                mock.patch.object(X, "CATALOG", [e]), mock.patch.object(X, "host_memory", return_value=host), \
                mock.patch.object(X, "hf_sizes", return_value=[t]), \
                mock.patch.object(X, "recommend", return_value=(8192, 1)), \
                mock.patch.object(X, "fit_mem", return_value={"words": "fits"}), contextlib.redirect_stdout(output):
            self.assertEqual(X.main(["xeway", "sizes"]), 0)

        output = io.StringIO()
        with mock.patch.object(X, "migrate_old_name", return_value=None), \
                mock.patch.object(X, "host_memory", side_effect=OSError("simulated host memory failure")), \
                contextlib.redirect_stdout(output):
            self.assertEqual(X.main(["xeway", "sizes"]), 1)
        self.assertIn("simulated host memory failure", output.getvalue())

    def test_sizes_real_installed_state_helper_fault_and_valid_control(self):
        models = self.root / "models"
        folder = models / "model-Q4"
        folder.mkdir(parents=True)
        artifact = folder / "Q4-00001-of-00001.gguf"
        artifact.write_bytes(b"good")
        e = {"family": "generic", "group": "g", "title": "Generic", "repo": "org/repo", "ple": 0,
             "memory_unknown": True, "pattern": r"^Q4/(?P<tier>Q4)-(?P<i>[0-9]{5})-of-(?P<n>[0-9]{5})\.gguf$",
             "dir": "model-{tier}", "pack": "", "id": "cfg-{tier}"}
        hub = [{"path": "Q4/Q4-00001-of-00001.gguf", "size": 4, "lfs": {"oid": sha(b"good")}}]
        host = {"cards": 1, "vram": 24 * GiB, "ram": 64 * GiB}
        patches = [mock.patch.object(X, "MODELS_DIR", models), mock.patch.object(X, "PACKS_DIR", self.root / "packs"),
                   mock.patch.object(X, "hf_files", return_value=hub), mock.patch.object(X, "models", return_value=[]),
                   mock.patch.object(X, "CATALOG", [e]), mock.patch.object(X, "host_memory", return_value=host),
                   mock.patch.object(X, "migrate_old_name", return_value=None)]
        for patch in patches:
            patch.start()
        try:
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(X.main(["xeway", "sizes"]), 0)
            real_lstat = X.os.lstat

            def lstat(path):
                if Path(path) == artifact:
                    raise PermissionError(f"simulated sizes lstat failure for {artifact}")
                return real_lstat(path)

            with mock.patch.object(X.os, "lstat", new=lstat):
                with self.assertRaisesRegex(X.ArtifactStateError, "could not inspect local artifact"):
                    X.hf_sizes(e)
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    rc = X.main(["xeway", "sizes"])
            self.assertEqual(rc, 1)
            self.assertIn(str(artifact), output.getvalue())
            self.assertIn("simulated sizes lstat failure", output.getvalue())
        finally:
            for patch in reversed(patches):
                patch.stop()

    def test_recommend_host_fit_and_valid_controls(self):
        output = io.StringIO()
        with mock.patch.object(X, "migrate_old_name", return_value=None), \
                mock.patch.object(X, "host_memory", side_effect=OSError("simulated recommend host failure")), \
                contextlib.redirect_stdout(output):
            self.assertEqual(X.main(["xeway", "recommend"]), 1)
        self.assertIn("simulated recommend host failure", output.getvalue())

        m = {"id": "cfg", "error": None, "cfg": {"args": []}}
        need = {"family": {}, "resident": GiB, "memory_unknown": False}
        host = {"cards": 1, "vram": 24 * GiB, "ram": 64 * GiB}
        common = [mock.patch.object(X, "migrate_old_name", return_value=None),
                  mock.patch.object(X, "models", return_value=[m]), mock.patch.object(X, "host_memory", return_value=host),
                  mock.patch.object(X, "model_need", return_value=need),
                  mock.patch.object(X, "host_for", return_value=host), mock.patch.object(X, "gpus_of", return_value=1),
                  mock.patch.object(X, "ctx_of", return_value=8192), mock.patch.object(X, "par_of", return_value=1)]
        output = io.StringIO()
        with contextlib.ExitStack() as stack:
            for patch in common:
                stack.enter_context(patch)
            stack.enter_context(mock.patch.object(X, "fit_mem", side_effect=ValueError("simulated fit state")))
            with contextlib.redirect_stdout(output):
                self.assertEqual(X.main(["xeway", "recommend", "cfg"]), 1)
        self.assertIn("simulated fit state", output.getvalue())

        output = io.StringIO()
        with contextlib.ExitStack() as stack:
            for patch in common:
                stack.enter_context(patch)
            stack.enter_context(mock.patch.object(X, "fit_mem", return_value={"kv": GiB, "share": 0.1,
                                                                              "words": "fits", "note": "", "ok": True}))
            stack.enter_context(mock.patch.object(X, "recommend", return_value=(8192, 1)))
            stack.enter_context(mock.patch.object(X, "par_cap", return_value=0))
            with contextlib.redirect_stdout(output):
                self.assertEqual(X.main(["xeway", "recommend", "cfg"]), 0)
        self.assertIn("recommended 8K x1", output.getvalue())


class R9PlanningWarnings(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.root = Path(self.tmp.name)
        self.folder = self.root / "model"
        self.folder.mkdir()
        self.models = self.root / "models"
        self.models.mkdir()
        self.e = {"family": "generic", "title": "Generic", "repo": "org/repo"}
        self.x = {"path": "a.gguf", "name": "a.gguf", "size": 4, "sha256": sha(b"good")}
        self.t = {"label": "target", "tier": "Q4", "sub": "", "id": "cfg", "config": None,
                  "dir": self.folder, "files": [self.x], "parts": [], "pack": None,
                  "drafter": None, "drafter_pack": None}

    def tearDown(self):
        self.tmp.cleanup()

    def lstat_fault(self, path):
        real = X.os.lstat

        def lstat(candidate):
            if Path(candidate) == Path(path):
                raise PermissionError(f"simulated later candidate failure for {path}")
            return real(candidate)
        return mock.patch.object(X.os, "lstat", new=lstat)

    def combined(self):
        record_dir = self.models / "record-model"
        record_dir.mkdir()
        target = self.root / "record-target.json"
        target.write_text(json.dumps({"files": {}}))
        record = record_dir / X.SOURCE_FILE
        record.symlink_to(target)
        y = {"path": "b.gguf", "name": "b.gguf", "size": 5, "sha256": sha(b"other")}
        x2 = dict(y)
        t = dict(self.t, files=[self.x, x2])
        other = {"label": "other", "dir": self.root / "other", "files": [y]}
        other["dir"].mkdir()
        candidate = other["dir"] / "b.gguf"
        candidate.write_bytes(b"other")
        patches = [mock.patch.object(X, "MODELS_DIR", self.models),
                   mock.patch.object(X, "hf_sizes", return_value=[other]),
                   mock.patch.object(X, "capability_error", return_value=""),
                   mock.patch.object(X.subprocess, "Popen", side_effect=AssertionError("unexpected Popen")),
                   mock.patch.object(X.subprocess, "run", side_effect=AssertionError("unexpected run"))]
        return record, t, candidate, patches

    def test_warning_plus_later_error_survives_plan_fetch_and_cli_without_duplication(self):
        record, t, candidate, patches = self.combined()
        for patch in patches:
            patch.start()
        try:
            with self.lstat_fault(candidate):
                plan = X.fetch_plan(self.e, t)
            self.assertIn("error", plan)
            self.assertEqual(plan["get"], [])
            self.assertEqual(plan["link"], {})
            self.assertEqual(len(plan["warnings"]), 1)
            self.assertIn("payload was not authenticated", plan["warnings"][0])
            self.assertIn(str(record), plan["warnings"][0])

            said = []
            with self.lstat_fault(candidate):
                result = X.fetch(self.e, t, say=said.append)
            self.assertIsNone(result)
            self.assertEqual(sum("payload was not authenticated" in line for line in said), 1)
            self.assertEqual(sum("no download or link was scheduled" in line for line in said), 1)

            output = io.StringIO()
            with mock.patch.object(X, "migrate_old_name", return_value=None), \
                    mock.patch.object(X, "CATALOG", [self.e]), mock.patch.object(X, "hf_sizes", return_value=[t]), \
                    mock.patch.object(X, "fetch_plan", return_value=plan), contextlib.redirect_stdout(output):
                rc = X.main(["xeway", "get", "generic", "Q4", "--yes"])
            self.assertEqual(rc, 1)
            self.assertEqual(output.getvalue().count("payload was not authenticated"), 1)
            self.assertEqual(output.getvalue().count("no download or link was scheduled"), 1)
            self.assertNotIn("GB to download", output.getvalue())

            external = ["earlier warning"]
            with self.lstat_fault(candidate):
                with self.assertRaises(PermissionError):
                    X._fetch_plan(self.e, t, external)
            self.assertEqual(external[0], "earlier warning")
            self.assertEqual(len(external), 2)
            self.assertIn("payload was not authenticated", external[1])
        finally:
            for patch in reversed(patches):
                patch.stop()

    def test_warning_free_valid_control(self):
        with mock.patch.object(X, "MODELS_DIR", self.models), \
                mock.patch.object(X, "hf_sizes", return_value=[]):
            plan = X.fetch_plan(self.e, self.t)
        self.assertNotIn("error", plan)
        self.assertEqual(plan["warnings"], [])
        self.assertEqual([item["dst"] for item in plan["get"]], [self.folder / "a.gguf"])


class R9ProcessSafety(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.root = Path(self.tmp.name)
        self.children = []
        self.reap_lock = threading.Lock()
        X.FETCH_PROCS[:] = []

    def tearDown(self):
        for proc in reversed(self.children):
            self.reap(proc)
        X.FETCH_PROCS[:] = []
        self.tmp.cleanup()

    def reap(self, proc):
        with self.reap_lock:
            if proc.returncode is None:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                proc.wait(timeout=2)
            for stream in (proc.stdout, proc.stderr):
                if stream is not None:
                    stream.close()
        self.assertIsNotNone(proc.returncode)
        self.assertFalse(Path(f"/proc/{proc.pid}").exists(), f"child {proc.pid} remains in /proc")

    def spawn(self, ignoring=False):
        ready = self.root / f"ready-{len(self.children)}"
        handler = "signal.signal(signal.SIGTERM, signal.SIG_IGN); " if ignoring else ""
        script = ("import pathlib,signal,sys,time; " + handler +
                  "pathlib.Path(sys.argv[1]).write_text('ready'); time.sleep(60)")
        proc = subprocess.Popen([sys.executable, "-c", script, str(ready)],
                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        self.children.append(proc)
        deadline = time.monotonic() + 5
        while not ready.exists() and proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.01)
        if not ready.exists():
            self.reap(proc)
            self.fail("controlled child did not become ready")
        return proc

    def watchdog(self, proc):
        timer = threading.Timer(10.0, self.reap, args=(proc,))
        timer.daemon = True
        timer.start()
        return timer

    def assert_reaped_before_cleanup(self, proc, returncode):
        self.assertEqual(proc.returncode, returncode)       # attribute, not a reaping poll()
        self.assertFalse(Path(f"/proc/{proc.pid}").exists())

    def test_real_cooperative_and_sigterm_ignoring_children(self):
        cooperative = self.spawn()
        timer = self.watchdog(cooperative)
        try:
            result = X._stop_process(cooperative, timeout=0.2)
            self.assertEqual(result["actions"], ["terminate", "wait"])
            self.assertEqual(result["timeouts"], [])
            self.assertTrue(result["stopped"])
            self.assert_reaped_before_cleanup(cooperative, -signal.SIGTERM)
        finally:
            timer.cancel()
            self.reap(cooperative)

        ignoring = self.spawn(ignoring=True)
        timer = self.watchdog(ignoring)
        try:
            result = X._stop_process(ignoring, timeout=0.2)
            self.assertEqual(result["actions"], ["terminate", "wait-timeout", "kill", "wait"])
            self.assertEqual(result["timeouts"], ["first"])
            self.assertTrue(result["stopped"])
            self.assert_reaped_before_cleanup(ignoring, -signal.SIGKILL)
            words = X._stop_words([result])
            self.assertIn("SIGKILL", words)
            self.assertIn("child reaped", words)
            self.assertNotIn("stop outcome UNKNOWN", words)
        finally:
            timer.cancel()
            self.reap(ignoring)

    def test_already_exited_positive_control(self):
        proc = subprocess.Popen([sys.executable, "-c", "pass"], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        self.children.append(proc)
        proc.wait(timeout=5)
        result = X._stop_process(proc, timeout=0.2)
        self.assertEqual(result["actions"], ["already-exited"])
        self.assertTrue(result["stopped"])
        self.assert_reaped_before_cleanup(proc, 0)

    def test_stop_failure_is_unknown_and_global_state_is_cleared(self):
        events = []

        class Fake:
            returncode = None

            def poll(self):
                return None

            def terminate(self):
                events.append("terminate")

            def kill(self):
                events.append("kill")
                raise OSError("simulated kill failure")

            def wait(self, timeout=None):
                events.append(("wait", timeout))
                raise subprocess.TimeoutExpired("fake", timeout)

        fake = Fake()
        X.FETCH_PROCS[:] = [fake]
        results = X._stop_processes([fake])
        self.assertEqual(X.FETCH_PROCS, [])
        self.assertFalse(results[0]["stopped"])
        words = X._stop_words(results)
        self.assertIn("stop outcome UNKNOWN", words)
        self.assertIn("simulated kill failure", words)
        self.assertIn("second wait timed out", words)
        self.assertNotIn("stop errors: none", words)
        self.assertTrue(all(isinstance(call[1], (int, float)) and call[1] > 0
                            for call in events if isinstance(call, tuple)))

    def test_download_spawn_failure_stops_started_child_and_clears_state(self):
        events = []

        class Fake:
            returncode = None

            def poll(self):
                return None

            def terminate(self):
                events.append("terminate")
                self.returncode = -signal.SIGTERM

            def wait(self, timeout=None):
                events.append(("wait", timeout))
                return self.returncode

        fake = Fake()
        folder = self.root / "model"
        folder.mkdir()
        e = {"family": "generic", "title": "Generic", "repo": "org/repo", "revision": "rev"}
        t = {"label": "Q4", "dir": folder, "files": [], "parts": [], "pack": None,
             "drafter": None, "drafter_pack": None}
        gets = [{"repo": "org/repo", "path": name, "name": name, "dst": folder / name,
                 "size": 4, "sha256": sha(b"good")} for name in ("a.gguf", "b.gguf")]
        plan = {"link": {}, "get": gets, "bytes": 8, "warnings": []}
        said = []
        with mock.patch.object(X, "capability_error", return_value=""), \
                mock.patch.object(X, "fetch_plan", return_value=plan), \
                mock.patch.object(X, "disk_need", return_value={"bytes": 0, "headroom": 0, "free": 1}), \
                mock.patch.object(X.subprocess, "Popen", side_effect=[fake, OSError("simulated spawn failure")]):
            result = X.fetch(e, t, say=said.append)
        self.assertIsNone(result)
        self.assertEqual(X.FETCH_PROCS, [])
        self.assertEqual(events[0], "terminate")
        self.assertEqual(events[1][0], "wait")
        self.assertGreater(events[1][1], 0)
        message = "\n".join(said)
        self.assertIn("simulated spawn failure", message)
        self.assertIn("child reaped", message)
        self.assertIn("fetch is incomplete", message)


class R9ConfigDestinations(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def base(self, case, templated):
        folder = case / "models" / "cfg"
        folder.mkdir(parents=True)
        (folder / "model.gguf").write_bytes(b"good")
        configs = case / "configs"
        configs.mkdir()
        state = case / "state"
        state.mkdir()
        rel = case / "release"
        rel.mkdir()
        e = {"plain": not templated, "family": "generic", "title": "Generic", "repo": "org/repo",
             "arch": "test", "args": [], "max_ctx": 4096}
        t = {"id": "cfg", "label": "Q4", "tier": "Q4", "sub": "", "dir": folder,
             "files": [{"name": "model.gguf"}], "parts": [], "pack": None,
             "drafter": None, "drafter_pack": None, "mmproj": None}
        template = None
        if templated:
            toksrc = case / "template-tokenizer"
            toksrc.mkdir()
            (toksrc / "vocab.json").write_text("{}")
            template = {"id": "old", "cfg": {"args": ["--native", str(case / "old.gguf")],
                                             "tokenizer": str(toksrc)}}
        return e, t, configs, state, rel, template

    def invoke(self, case, e, t, configs, state, rel, template, target=None):
        said = []
        real_lstat = X.os.lstat

        def lstat(path):
            if target is not None and Path(path) == Path(target):
                raise PermissionError(f"simulated config destination lstat failure for {path}")
            return real_lstat(path)

        patches = [mock.patch.object(X, "CONFIGS", configs), mock.patch.object(X, "STATE", state),
                   mock.patch.object(X, "capability_error", return_value=None),
                   mock.patch.object(X, "fetch_plan", return_value={"get": [], "link": {}, "bytes": 0, "warnings": []}),
                   mock.patch.object(X, "disk_need", return_value={"bytes": 0, "headroom": 0, "free": 1}),
                   mock.patch.object(X, "release_for", return_value=rel),
                   mock.patch.object(X, "default_release", return_value=rel),
                   mock.patch.object(X, "build_drafter_pack", return_value=None),
                   mock.patch.object(X, "build_tokenizer", return_value=None),
                   mock.patch.object(X, "template_for", return_value=template),
                   mock.patch.object(X, "all_cards_cfg", side_effect=lambda cfg: copy.deepcopy(cfg)),
                   mock.patch.object(X, "running", return_value=None),
                   mock.patch.object(X, "drafter_enabled", return_value=True),
                   mock.patch.object(X.subprocess, "Popen", side_effect=AssertionError("unexpected Popen")),
                   mock.patch.object(X.subprocess, "run", side_effect=AssertionError("unexpected run"))]
        if target is not None:
            patches.append(mock.patch.object(X.os, "lstat", new=lstat))
        for patch in patches:
            patch.start()
        try:
            try:
                result = X.fetch(e, t, say=said.append)
                escaped = None
            except Exception as ex:
                result, escaped = None, ex
        finally:
            for patch in reversed(patches):
                patch.stop()
        return result, said, escaped

    def assert_failed(self, result, said, escaped, path, preserved=True):
        self.assertIsNone(escaped)
        self.assertIsNone(result)
        text = "\n".join(said)
        self.assertIn(str(path), text)
        self.assertTrue("no config written" in text or "no rollback" in text, text)
        self.assertNotIn("xeway start cfg", text)
        self.assertTrue(preserved)

    def test_absent_and_writer_generated_existing_positive_controls(self):
        for templated in (False, True):
            with self.subTest(templated=templated):
                case = self.root / f"positive-{templated}"
                case.mkdir()
                e, t, configs, state, rel, template = self.base(case, templated)
                args = (case, e, t, configs, state, rel, template)
                result, said, escaped = self.invoke(*args)
                self.assertIsNone(escaped)
                self.assertEqual(result, "cfg")
                path = configs / "cfg.json"
                self.assertTrue(path.is_file() and not path.is_symlink())
                before = path.read_bytes()
                before_stat = os.lstat(path)
                result, said, escaped = self.invoke(*args)
                self.assertIsNone(escaped)
                self.assertEqual(result, "cfg")
                self.assertEqual(path.read_bytes(), before)
                after_stat = os.lstat(path)
                self.assertEqual((after_stat.st_ino, after_stat.st_mtime_ns),
                                 (before_stat.st_ino, before_stat.st_mtime_ns))
                self.assertIn("cfg.json exists: not overwritten", "\n".join(said))
                self.assertNotIn("config: cfg.json", "\n".join(said))
                self.assertEqual(list(configs.glob(".cfg.json.*.tmp")), [])

    def test_invalid_regular_destinations_fail_visibly(self):
        for templated in (False, True):
            for kind in ("malformed", "wrong-top-level", "different-identity", "unreadable"):
                with self.subTest(templated=templated, kind=kind):
                    case = self.root / f"{kind}-{templated}"
                    case.mkdir()
                    e, t, configs, state, rel, template = self.base(case, templated)
                    args = (case, e, t, configs, state, rel, template)
                    path = configs / "cfg.json"
                    if kind == "malformed":
                        path.write_bytes(b"DO-NOT-OVERWRITE")
                    elif kind == "wrong-top-level":
                        path.write_bytes(b"[]")
                    else:
                        result, _said, escaped = self.invoke(*args)       # writer-generated identity fixture
                        self.assertIsNone(escaped)
                        self.assertEqual(result, "cfg")
                        if kind == "different-identity":
                            cfg = json.loads(path.read_text())
                            cfg["cwd"] = str(configs / "other")
                            cfg["tokenizer"] = str(configs / "other" / "tokenizer")
                            cfg["log"] = str(state / "other.engine.log")
                            path.write_text(json.dumps(cfg, indent=2))
                    before = path.read_bytes()
                    if kind == "unreadable":
                        path.chmod(0)
                    try:
                        result, said, escaped = self.invoke(*args)
                        self.assert_failed(result, said, escaped, path)
                        if kind == "unreadable":
                            self.assertIn("unreadable or malformed", "\n".join(said))
                    finally:
                        if kind == "unreadable":
                            path.chmod(0o600)
                    self.assertEqual(path.read_bytes(), before)

    def test_symlink_directory_fifo_and_injected_lstat_faults(self):
        for templated in (False, True):
            for kind in ("symlink", "directory", "fifo", "lstat"):
                with self.subTest(templated=templated, kind=kind):
                    case = self.root / f"{kind}-{templated}"
                    case.mkdir()
                    e, t, configs, state, rel, template = self.base(case, templated)
                    args = (case, e, t, configs, state, rel, template)
                    path = configs / "cfg.json"
                    target = None
                    if kind == "symlink":
                        result, _said, escaped = self.invoke(*args)
                        self.assertIsNone(escaped)
                        self.assertEqual(result, "cfg")
                        destination = case / "valid-target.json"
                        path.rename(destination)
                        path.symlink_to(destination.name)
                        before = destination.read_bytes()
                    elif kind == "directory":
                        path.mkdir()
                    elif kind == "fifo":
                        os.mkfifo(path)
                    else:
                        target = path
                    result, said, escaped = self.invoke(*args, target=target)
                    self.assert_failed(result, said, escaped, path)
                    text = "\n".join(said)
                    if kind == "symlink":
                        self.assertIn("found symlink", text)
                        self.assertTrue(path.is_symlink())
                        self.assertEqual(destination.read_bytes(), before)
                    elif kind == "directory":
                        self.assertIn("found directory", text)
                        self.assertTrue(path.is_dir())
                    elif kind == "fifo":
                        self.assertIn("found other", text)
                        self.assertTrue(stat.S_ISFIFO(os.lstat(path).st_mode))
                    else:
                        self.assertIn("simulated config destination lstat failure", text)
                        self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
