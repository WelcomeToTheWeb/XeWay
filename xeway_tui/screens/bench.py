"""5 Bench: split two-pane Benchmark Builder + Results History, live progress, and comparison table."""
from __future__ import annotations

import time
from rich.markup import escape as esc
from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widget import Widget
from textual.widgets import Button, Checkbox, DataTable, Input, ProgressBar, Select, Static


class BenchPane(Widget):
    """Configure, launch, monitor, and compare XeWay benchmarks."""

    BINDINGS = [
        ("s", "stop_bench", "Stop Run"),
        ("x", "remove_result", "Remove Result"),
    ]

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._model_id: str | None = None
        self._test_idx: int = 0
        self._at_idx: int = 2
        self._rounds: int = 1
        self._cmp_key: str = "__none__"
        self._picked_values: set[str] = set()
        self._flags_text: str = ""
        self._jobs_cache: dict = {"t": 0.0, "jobs": [], "toggles": {}}
        self._job_ids: list[str] = []
        self._last_jobs_sig = None
        self._last_model_opts = None
        self._last_toggle_opts = None
        self._suppress_select = False

    def compose(self) -> ComposeResult:
        with Horizontal(classes="section-header"):
            yield Static("BENCHMARK", classes="section-title")
            yield Static("Compare model settings on this machine", classes="section-meta")
        yield Static("", id="bench-empty", classes="empty-card")
        with Horizontal(id="bench-split"):
            with VerticalScroll(id="bench-builder"):
                yield Static("Model", classes="field-label")
                yield Select([], allow_blank=True, prompt="Select model", compact=True, id="bench-model")
                yield Static("Test", classes="field-label")
                yield Select([], allow_blank=True, prompt="Select test", compact=True, id="bench-test")
                yield Static("", id="bench-test-about")
                yield Static("Requests at once", classes="field-label")
                yield Select([], allow_blank=True, prompt="Select concurrency", compact=True, id="bench-at")
                yield Static("Rounds", classes="field-label")
                yield Select([(f"{i} round{'s' if i > 1 else ''}", i) for i in (1, 2, 3)],
                             value=1, allow_blank=False, compact=True, id="bench-rounds")
                yield Static("Compare setting", classes="field-label")
                yield Select([("Nothing (measure as configured)", "__none__")],
                             value="__none__", allow_blank=False, compact=True, id="bench-cmp")
                yield Static("", id="bench-cmp-note")
                yield Vertical(id="bench-values-wrap")
                yield Input(placeholder="Extra flags for second run…", compact=True, id="bench-flags")
                yield Static("", id="bench-plan-text")
                with Horizontal(classes="action-bar"):
                    yield Button("Start Benchmark", id="bench-btn-start", variant="primary", compact=True)
                    yield Button("Stop (s)", id="bench-btn-stop", variant="error", compact=True)
            with Vertical(id="bench-results-pane"):
                with Horizontal(classes="action-bar"):
                    yield Button("Remove Result (x)", id="bench-btn-remove", variant="error", compact=True)
                yield DataTable(id="bench-jobs-table", cursor_type="row", zebra_stripes=True)
                with VerticalScroll(id="bench-detail-box"):
                    yield Static("", id="bench-detail-head")
                    yield ProgressBar(total=100, show_eta=False, id="bench-progress")
                    yield Static("", id="bench-progress-label")
                    yield DataTable(id="bench-detail-table", cursor_type="row", zebra_stripes=True)
                    yield Static("", id="bench-detail-env")

    def on_mount(self) -> None:
        jt = self.query_one("#bench-jobs-table", DataTable)
        jt.add_columns("State", "When", "Test", "Settings", "Best", "Model")
        dt = self.query_one("#bench-detail-table", DataTable)
        dt.add_columns("Setting", "At once", "tok/s", "A chat", "TTFT s", "Prompt", "Drafts", "Right", "Change")
        self.query_one("#bench-flags", Input).display = False
        self.query_one("#bench-progress", ProgressBar).display = False
        self.query_one("#bench-progress-label", Static).display = False
        self._init_static_selects()

    def _init_static_selects(self) -> None:
        try:
            B = self.app.bench_mod()
        except Exception:
            return
        self._suppress_select = True
        try:
            test_opts = [(title, i) for i, (_k, title, _about) in enumerate(B.TESTS)]
            self.query_one("#bench-test", Select).set_options(test_opts)
            self.query_one("#bench-test", Select).value = self._test_idx
            self.query_one("#bench-test-about", Static).update(f"[#8a8f9e]{esc(B.TESTS[self._test_idx][2])}[/]")

            at_opts = [(", ".join(map(str, xs)) + " at once", i) for i, xs in enumerate(B.AT_ONCE)]
            self.query_one("#bench-at", Select).set_options(at_opts)
            self.query_one("#bench-at", Select).value = min(self._at_idx, len(B.AT_ONCE) - 1)
        finally:
            self._suppress_select = False

    def focus_primary(self) -> None:
        if self.query_one("#bench-split", Horizontal).display:
            self.query_one("#bench-model", Select).focus()

    def _bench_models(self) -> list[dict]:
        on = {sn["running"]["id"] for sn in self.app.live_view.get("snaps") or []}
        ms = [m for m in self.app.live_view.get("models") or [] if not m.get("error")]
        return sorted(ms, key=lambda m: (m["id"] not in on, m["id"]))

    def _current_model(self) -> dict | None:
        ms = self._bench_models()
        if not ms:
            return None
        m = next((x for x in ms if x["id"] == self._model_id), None) or ms[0]
        self._model_id = m["id"]
        return m

    def _bench_toggles(self) -> list[dict]:
        m = self._current_model()
        if m is None:
            return []
        cache = self._jobs_cache["toggles"]
        if m["id"] in cache and cache[m["id"]][0] == m["cfg"]:
            return cache[m["id"]][1]
        try:
            got = self.app.bench_mod().toggles(self.app.X, m)
        except Exception as ex:
            self.app.jobs.say(f"! settings of {m['id']}: {ex}")
            got = []
        cache[m["id"]] = (m["cfg"], got or [])
        return cache[m["id"]][1]

    def _current_toggle(self) -> dict | None:
        if self._cmp_key == "__none__":
            return None
        return next((tg for tg in self._bench_toggles() if tg["key"] == self._cmp_key), None)

    def _bench_jobs(self, force: bool = False) -> list[dict]:
        c = self._jobs_cache
        if force or time.monotonic() - c["t"] > 1.0:
            try:
                c["jobs"] = self.app.bench_mod().jobs(60)
            except Exception as ex:
                c["jobs"] = []
                self.app.jobs.say(f"! benchmark results: {ex}")
            c["t"] = time.monotonic()
        return c["jobs"]

    def _active_job(self) -> dict | None:
        return next((j for j in self._bench_jobs() if j.get("status") in ("starting", "running", "stopping")), None)

    def build_spec(self) -> dict:
        B = self.app.bench_mod()
        m = self._current_model()
        if m is None:
            raise ValueError("no model is installed")
        spec = {
            "model": m["id"],
            "test": B.TEST_KEYS[self._test_idx],
            "at_once": B.AT_ONCE[self._at_idx],
            "repeat": self._rounds,
        }
        tg = self._current_toggle()
        if tg:
            if tg.get("text"):
                vals = [self._flags_text.strip()]
            else:
                vals = [v for v in tg["values"] if repr(v) in self._picked_values and v != tg["current"]]
            spec["variants"] = B.compare_variants(self.app.X, m, tg["key"], vals)
        return spec

    def plan_summary(self) -> str:
        try:
            spec = self.build_spec()
        except ValueError as ex:
            return str(ex)
        except Exception:
            return ""
        n = len(spec.get("variants") or [1])
        m = self._current_model()
        on = {sn["running"]["id"] for sn in self.app.live_view.get("snaps") or []}
        restarts = n - 1 + (0 if m and m["id"] in on else 1)
        return (
            f"{n} setting{'s' if n > 1 else ''} × {'/'.join(map(str, spec['at_once']))} at once"
            + (f" × {spec['repeat']} rounds" if spec["repeat"] > 1 else "")
            + (f"; restarts {restarts} time{'s' if restarts > 1 else ''}" if restarts else "")
        )

    def refresh_view(self, force_jobs: bool = False) -> None:
        empty = self.query_one("#bench-empty", Static)
        split = self.query_one("#bench-split", Horizontal)
        try:
            B = self.app.bench_mod()
        except Exception as ex:
            empty.display = True
            empty.update(f"[bold #ff5f5f]Benchmark module unavailable:[/] {esc(str(ex))}")
            split.display = False
            return

        ms = self._bench_models()
        if not ms:
            empty.display = True
            empty.update("[bold]No model to benchmark.[/]\n[#8a8f9e]Install a model from [bold #38a3ff]3 Catalog[/] first.[/]")
            split.display = False
            return

        empty.display = False
        split.display = True
        if (self.app.size.width or 100) < 105:
            split.add_class("stacked")
        else:
            split.remove_class("stacked")
        on = {sn["running"]["id"] for sn in self.app.live_view.get("snaps") or []}
        m = self._current_model()

        # Refresh model selector only when list changes
        model_opts = [
            (self.app.label_of(x, x["id"])[0] + (" (running)" if x["id"] in on else ""), x["id"])
            for x in ms
        ]
        if model_opts != self._last_model_opts:
            self._suppress_select = True
            try:
                sel = self.query_one("#bench-model", Select)
                sel.set_options(model_opts)
                sel.value = m["id"]
                self._last_model_opts = model_opts
            finally:
                self._suppress_select = False

        # Refresh compare toggle options when model/toggles change
        toggles = self._bench_toggles()
        tog_opts = [("Nothing (measure as configured)", "__none__")] + [
            (
                f"{tg['title']}" + ("" if tg.get("text") else f" (now {B.value_words(tg['key'], tg['current'], self.app.X)})"),
                tg["key"],
            )
            for tg in toggles
        ]
        if tog_opts != self._last_toggle_opts:
            self._suppress_select = True
            try:
                csel = self.query_one("#bench-cmp", Select)
                csel.set_options(tog_opts)
                valid_keys = {k for _, k in tog_opts}
                if self._cmp_key not in valid_keys:
                    self._cmp_key = "__none__"
                    self._picked_values.clear()
                csel.value = self._cmp_key
                self._last_toggle_opts = tog_opts
            finally:
                self._suppress_select = False
            self._rebuild_value_controls()

        active = self._active_job()
        start_btn = self.query_one("#bench-btn-start", Button)
        stop_btn = self.query_one("#bench-btn-stop", Button)
        start_btn.disabled = active is not None
        start_btn.label = "Running…" if active is not None else "Start Benchmark"
        start_btn.refresh(layout=True)
        stop_btn.disabled = active is None
        self.query_one("#bench-plan-text", Static).update(
            "One benchmark runs at a time." if active else esc(self.plan_summary())
        )

        # Jobs list
        js = self._bench_jobs(force=force_jobs)
        g = self.app.g
        jt = self.query_one("#bench-jobs-table", DataTable)
        rows = []
        sig = []
        test_titles = {k: t for k, t, _ in B.TESTS}
        for j in js:
            sp = j.get("spec") or {}
            best = max((r.get("tok_s") or 0 for r in B.table_rows(j)), default=0)
            st = j.get("status")
            mark, col = {
                "done": (g.ok, "#00d787"),
                "failed": (g.no, "#ff5f5f"),
                "stopped": (g.warn, "#ffaf00"),
            }.get(st, (g.on, "#38a3ff"))
            nv = len(sp.get("variants") or [])
            rows.append((
                j["id"],
                Text(f"{mark} {st}", style=col),
                (j.get("created") or "")[5:16],
                test_titles.get(sp.get("test"), "?"),
                f"{nv} set",
                f"{best:.1f} t/s" if best else str(st),
                j.get("model_label") or sp.get("model", ""),
            ))
            sig.append((j["id"], st, round(best, 1), (j.get("progress") or {}).get("done")))

        if sig != self._last_jobs_sig:
            cur_id = None
            if self._job_ids and jt.row_count and 0 <= jt.cursor_row < len(self._job_ids):
                cur_id = self._job_ids[jt.cursor_row]
            jt.clear()
            for r in rows:
                jt.add_row(*r[1:], key=r[0])
            self._job_ids = [r[0] for r in rows]
            if cur_id in self._job_ids:
                jt.move_cursor(row=self._job_ids.index(cur_id))
            self._last_jobs_sig = sig

        self.query_one("#bench-btn-remove", Button).disabled = not js
        sel_j = self._selected_job(js, active)
        self._refresh_detail(B, sel_j)

    def _selected_job(self, js: list[dict], active: dict | None) -> dict | None:
        if not js:
            return None
        jt = self.query_one("#bench-jobs-table", DataTable)
        idx = jt.cursor_row if jt.row_count else 0
        if 0 <= idx < len(js):
            return js[idx]
        return active or js[0]

    def _rebuild_value_controls(self) -> None:
        wrap = self.query_one("#bench-values-wrap", Vertical)
        wrap.remove_children()
        flags_inp = self.query_one("#bench-flags", Input)
        note_w = self.query_one("#bench-cmp-note", Static)
        tg = self._current_toggle()
        if tg is None:
            note_w.display = False
            flags_inp.display = False
            return
        note = tg.get("note") or ""
        note_w.display = bool(note)
        note_w.update(f"[#8a8f9e]{esc(note)}[/]")
        if tg.get("text"):
            flags_inp.display = True
            flags_inp.value = self._flags_text
            return
        flags_inp.display = False
        B = self.app.bench_mod()
        for v in tg["values"]:
            is_cur = v == tg["current"]
            word = B.value_words(tg["key"], v, self.app.X)
            cb = Checkbox(
                f"{word}{' (current)' if is_cur else ''}",
                value=is_cur or repr(v) in self._picked_values,
                disabled=is_cur,
            )
            cb._bench_repr = repr(v)
            wrap.mount(cb)

    def _refresh_detail(self, B, j: dict | None) -> None:
        head = self.query_one("#bench-detail-head", Static)
        pbar = self.query_one("#bench-progress", ProgressBar)
        plbl = self.query_one("#bench-progress-label", Static)
        dt = self.query_one("#bench-detail-table", DataTable)
        env_w = self.query_one("#bench-detail-env", Static)

        if j is None:
            head.update("[#8a8f9e]No benchmark results yet. Configure a test on the left and click Start.[/]")
            pbar.display = False
            plbl.display = False
            dt.clear()
            env_w.update("")
            return

        busy = j.get("status") in ("starting", "running", "stopping")
        st_col = "#38a3ff" if busy else "#00d787" if j.get("status") == "done" else "#ff5f5f"
        phase = f"  [#8a8f9e]{esc(str(j.get('phase', '')))}[/]" if j.get("phase") else ""
        head.update(f"[bold]{esc(j['id'])}[/]  [{st_col}]{esc(str(j.get('status')))}[/]{phase}")

        pr = j.get("progress") or {}
        if busy and pr and pr.get("total"):
            pbar.display = True
            plbl.display = True
            pbar.update(total=pr["total"], progress=pr.get("done", 0))
            plbl.update(f"[#8a8f9e]{pr.get('done', 0)} of {pr['total']} requests ({pr.get('at_once', '?')} at once)[/]")
        else:
            pbar.display = False
            plbl.display = False

        rows = B.table_rows(j)
        dt.clear()
        if rows:
            top_tok = max((r.get("tok_s") or 0 for r in rows), default=0) or 1

            def fnum(v, fmt="{:.1f}"):
                return fmt.format(v) if isinstance(v, (int, float)) else "-" if v is None else str(v)

            for r in rows:
                if r.get("error"):
                    dt.add_row(r["variant"], "—", Text(str(r["error"]), style="bold #ff5f5f"), "", "", "", "", "", "")
                    continue
                d = r.get("delta")
                d_txt = Text(f"{d:+.1f}%", style="#00d787" if d > 0 else "#ff5f5f" if d < 0 else "#8a8f9e") \
                    if d is not None else Text("", style="#8a8f9e")
                tok_txt = Text(
                    fnum(r.get("tok_s")),
                    style="bold #38a3ff" if r.get("tok_s") == top_tok else "#d6d8de",
                )
                drafts = f"{r['drafts']}%" if r.get("drafts") is not None else "-"
                dt.add_row(
                    r["variant"],
                    str(r["at_once"]),
                    tok_txt,
                    fnum(r.get("decode")),
                    fnum(r.get("ttft"), "{:.2f}"),
                    fnum(r.get("prompt_tok_s"), "{:.0f}"),
                    drafts,
                    str(r.get("right") or "-"),
                    d_txt,
                )

        env = j.get("env") or {}
        if env:
            cards = sorted({c.get("name") or "?" for c in env.get("cards") or []})
            env_w.update(
                f"[#8a8f9e]kernel {esc(str(env.get('kernel', '?')))}, "
                f"{len(env.get('cards') or [])} x {esc(', '.join(cards))}, "
                f"XeWay {esc(str(env.get('xeway', '')))}[/]"
            )
        else:
            env_w.update("")

    def on_select_changed(self, event: Select.Changed) -> None:
        if self._suppress_select or event.value is Select.NULL:
            return
        sid = event.select.id
        if sid == "bench-model":
            self._model_id = str(event.value)
            self._cmp_key = "__none__"
            self._picked_values.clear()
            self._last_toggle_opts = None
            self.refresh_view()
        elif sid == "bench-test":
            self._test_idx = int(event.value)
            try:
                B = self.app.bench_mod()
                self.query_one("#bench-test-about", Static).update(f"[#8a8f9e]{esc(B.TESTS[self._test_idx][2])}[/]")
            except Exception:
                pass
            self.query_one("#bench-plan-text", Static).update(esc(self.plan_summary()))
        elif sid == "bench-at":
            self._at_idx = int(event.value)
            self.query_one("#bench-plan-text", Static).update(esc(self.plan_summary()))
        elif sid == "bench-rounds":
            self._rounds = int(event.value)
            self.query_one("#bench-plan-text", Static).update(esc(self.plan_summary()))
        elif sid == "bench-cmp":
            self._cmp_key = str(event.value)
            self._picked_values.clear()
            self._rebuild_value_controls()
            self.query_one("#bench-plan-text", Static).update(esc(self.plan_summary()))

    def on_checkbox_changed(self, event: Checkbox.Changed) -> None:
        rep = getattr(event.checkbox, "_bench_repr", None)
        if rep is None:
            return
        if event.value:
            self._picked_values.add(rep)
        else:
            self._picked_values.discard(rep)
        self.query_one("#bench-plan-text", Static).update(esc(self.plan_summary()))

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "bench-flags":
            self._flags_text = event.value
            self.query_one("#bench-plan-text", Static).update(esc(self.plan_summary()))

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.data_table.id == "bench-jobs-table":
            try:
                B = self.app.bench_mod()
            except Exception:
                return
            js = self._bench_jobs()
            self._refresh_detail(B, self._selected_job(js, self._active_job()))

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id
        if bid == "bench-btn-start":
            self.ask_start_bench()
        elif bid == "bench-btn-stop":
            self.action_stop_bench()
        elif bid == "bench-btn-remove":
            self.action_remove_result()

    def ask_start_bench(self) -> None:
        if self._active_job():
            self.app.notify("A benchmark is already running — stop it first (s)", severity="warning")
            return
        m = self._current_model()
        if m is None:
            self.app.notify("No model is installed", severity="warning")
            return
        try:
            spec = self.build_spec()
        except ValueError as ex:
            self.app.notify(str(ex), severity="error")
            return
        lines = [
            self.plan_summary(),
            "",
            "The model's settings are restored at the end, and previously running servers restart.",
            "Chats to the model pause while it restarts.",
        ]

        def go():
            try:
                jid = self.app.bench_mod().start(self.app.X, spec)
            except (ValueError, OSError) as ex:
                self.app.notify(str(ex), severity="error")
                return
            self._jobs_cache["t"] = 0.0
            self.refresh_view(force_jobs=True)
            self.app.notify(f"Benchmark {jid} started (continues if TUI closes)", severity="information")

        self.app.open_confirm(
            f"Benchmark {self.app.name_of(m['id'])}?",
            lines,
            [("go", "Start", "accent")],
            lambda choice: go() if choice == "go" else None,
        )

    def action_stop_bench(self) -> None:
        a = self._active_job()
        if a is None:
            self.app.notify("No benchmark is currently running")
            return

        def go():
            stopped = self.app.bench_mod().stop(a["id"])
            self._jobs_cache["t"] = 0.0
            self.refresh_view(force_jobs=True)
            self.app.notify("Stopping benchmark…" if stopped else "Benchmark had already finished")

        self.app.open_confirm(
            "Stop the benchmark?",
            [f"{a['id']}: active requests finish, then settings and previous servers are restored."],
            [("stop", "Stop", "bad")],
            lambda choice: go() if choice == "stop" else None,
        )

    def action_remove_result(self) -> None:
        js = self._bench_jobs()
        j = self._selected_job(js, None)
        if j is None:
            return

        def go():
            self.app.bench_mod().remove(j["id"])
            self._jobs_cache["t"] = 0.0
            self.refresh_view(force_jobs=True)
            self.app.notify(f"Removed benchmark result {j['id']}")

        self.app.open_confirm(
            f"Remove result {j['id']}?",
            ["Its figures and log files will be deleted."],
            [("del", "Remove", "bad")],
            lambda choice: go() if choice == "del" else None,
        )
