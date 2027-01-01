"""6 Logs: scrollable source tabs (Activity + all server logs) with RichLog, wrap, search, and follow."""
from __future__ import annotations

from pathlib import Path
from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal
from textual.widget import Widget
from textual.widgets import Button, Input, RichLog, Static, Tab, Tabs


class LogsPane(Widget):
    """View live Activity log and every server log file with wrap, filter, and tail follow."""

    BINDINGS = [
        ("w", "toggle_wrap", "Wrap"),
        ("f", "toggle_follow", "Follow"),
        ("/", "focus_filter", "Filter"),
        ("G", "jump_end", "End"),
    ]

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._sources: list[tuple[str, Path | None]] = []
        self._active_name: str = "Activity"
        self._wrap: bool = True
        self._follow: bool = True
        self._filter: str = ""
        self._last_sig = None

    def compose(self) -> ComposeResult:
        with Horizontal(classes="section-header"):
            yield Static("LOGS", classes="section-title")
            yield Static("", id="logs-meta", classes="section-meta")
        yield Tabs(id="logs-source-tabs")
        with Horizontal(id="logs-toolbar"):
            yield Input(placeholder="Filter log lines (/)…", id="logs-filter", compact=True)
            yield Button("Wrap: ON (w)", id="logs-btn-wrap", variant="primary", compact=True)
            yield Button("Follow: ON (f)", id="logs-btn-follow", variant="primary", compact=True)
            yield Button("End (G)", id="logs-btn-end", variant="default", compact=True)
        yield RichLog(id="logs-viewer", highlight=False, markup=False, wrap=True, auto_scroll=True)

    def focus_primary(self) -> None:
        self.query_one("#logs-viewer", RichLog).focus()

    def select_source(self, name: str) -> None:
        self._active_name = name
        self._last_sig = None
        self.refresh_view(force=True)

    def _source_by_name(self) -> tuple[str, Path | None]:
        for src in self._sources:
            if src[0] == self._active_name:
                return src
        return self._sources[0] if self._sources else ("Activity", None)

    def refresh_view(self, force: bool = False) -> None:
        srcs = self.app.log_sources()
        src_names = [n for n, _ in srcs]
        old_names = [n for n, _ in self._sources]
        if src_names != old_names:
            self._sources = srcs
            tabs = self.query_one("#logs-source-tabs", Tabs)
            tabs.clear()
            for i, (name, _p) in enumerate(srcs):
                tabs.add_tab(Tab(name, id=f"logtab-{i}"))
            if self._active_name not in src_names:
                self._active_name = src_names[0] if src_names else "Activity"
            idx = src_names.index(self._active_name) if self._active_name in src_names else 0
            tabs.active = f"logtab-{idx}"
            force = True
        else:
            self._sources = srcs

        src = self._source_by_name()
        lines = self.app.log_lines(src)
        flt = self._filter.strip().lower()
        shown = [ln for ln in lines if flt in ln.lower()] if flt else lines

        sig = (src[0], len(shown), shown[-1] if shown else "", self._wrap, self._filter)
        self.query_one("#logs-meta", Static).update(
            f"{src[0]}  ·  {len(shown)} line{'s' if len(shown) != 1 else ''}"
            + (f"  (filtered from {len(lines)})" if flt else "")
        )
        if not force and sig == self._last_sig:
            return
        self._last_sig = sig

        viewer = self.query_one("#logs-viewer", RichLog)
        viewer.wrap = self._wrap
        viewer.auto_scroll = self._follow
        viewer.clear()
        if not shown:
            msg = "Nothing here yet." if src[1] is None else "This log is empty."
            if flt:
                msg = f"No lines match {self._filter!r}."
            viewer.write(Text(msg, style="#8a8f9e"), scroll_end=False)
            return

        for line in shown:
            low = line.lstrip()
            if low.startswith(("!", "error", "Error", "ERROR", "Traceback")):
                style = "bold #ff5f5f"
            elif "warning" in low[:48].lower():
                style = "#ffaf00"
            else:
                style = "#d6d8de"
            viewer.write(Text(line, style=style), scroll_end=False)
        if self._follow:
            viewer.scroll_end(animate=False)

    def on_tabs_tab_activated(self, event: Tabs.TabActivated) -> None:
        if event.tab is None:
            return
        tid = event.tab.id or ""
        if tid.startswith("logtab-"):
            try:
                idx = int(tid.split("-", 1)[1])
                if 0 <= idx < len(self._sources):
                    self._active_name = self._sources[idx][0]
                    self._last_sig = None
                    self.refresh_view(force=True)
            except ValueError:
                pass

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "logs-filter":
            self._filter = event.value
            self.refresh_view(force=True)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "logs-filter":
            self.query_one("#logs-viewer", RichLog).focus()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id
        if bid == "logs-btn-wrap":
            self.action_toggle_wrap()
        elif bid == "logs-btn-follow":
            self.action_toggle_follow()
        elif bid == "logs-btn-end":
            self.action_jump_end()

    def action_toggle_wrap(self) -> None:
        self._wrap = not self._wrap
        btn = self.query_one("#logs-btn-wrap", Button)
        btn.label = f"Wrap: {'ON' if self._wrap else 'OFF'} (w)"
        btn.variant = "primary" if self._wrap else "default"
        btn.refresh(layout=True)
        self.refresh_view(force=True)

    def action_toggle_follow(self) -> None:
        self._follow = not self._follow
        btn = self.query_one("#logs-btn-follow", Button)
        btn.label = f"Follow: {'ON' if self._follow else 'OFF'} (f)"
        btn.variant = "primary" if self._follow else "default"
        btn.refresh(layout=True)
        viewer = self.query_one("#logs-viewer", RichLog)
        viewer.auto_scroll = self._follow
        if self._follow:
            viewer.scroll_end(animate=False)

    def action_focus_filter(self) -> None:
        self.query_one("#logs-filter", Input).focus()

    def action_jump_end(self) -> None:
        self.query_one("#logs-viewer", RichLog).scroll_end(animate=False)
