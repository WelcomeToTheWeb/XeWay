"""4 Presets: saved launch configurations with quick start, edit, and delete."""
from __future__ import annotations

from rich.markup import escape as esc
from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, VerticalScroll
from textual.widget import Widget
from textual.widgets import Button, DataTable, Static

from .. import model as M


class PresetsPane(Widget):
    """Manage reusable model presets."""

    BINDINGS = [
        ("e", "edit_preset", "Edit"),
        ("x", "delete_preset", "Delete"),
    ]

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._preset_names: list[str] = []
        self._last_sig = None

    def compose(self) -> ComposeResult:
        with Horizontal(classes="section-header"):
            yield Static("PRESETS", classes="section-title")
            yield Static("", id="presets-meta", classes="section-meta")
        with Horizontal(classes="action-bar"):
            yield Button("Start (Enter)", id="pre-btn-start", variant="success", compact=True)
            yield Button("Edit (e)", id="pre-btn-edit", variant="primary", compact=True)
            yield Button("Delete (x)", id="pre-btn-delete", variant="error", compact=True)
            yield Button("New Setup (n)", id="pre-btn-new", variant="default", compact=True)
        yield Static("", id="presets-empty", classes="empty-card")
        yield DataTable(id="presets-table", cursor_type="row", zebra_stripes=True)
        with VerticalScroll(id="presets-inspector"):
            yield Static("", id="presets-detail")

    def on_mount(self) -> None:
        table = self.query_one("#presets-table", DataTable)
        table.add_columns("State", "Preset", "Context", "Layout", "Access", "Model")

    def focus_primary(self) -> None:
        table = self.query_one("#presets-table", DataTable)
        if table.display and table.row_count:
            table.focus()
        else:
            self.query_one("#pre-btn-new", Button).focus()

    def _selected_preset(self) -> dict | None:
        ps = self.app.live_view.get("presets") or []
        if not ps:
            return None
        table = self.query_one("#presets-table", DataTable)
        idx = table.cursor_row if table.row_count else 0
        if 0 <= idx < len(ps):
            return ps[idx]
        return ps[0]

    def refresh_view(self) -> None:
        app, g, X = self.app, self.app.g, self.app.X
        lv = app.live_view
        ps = lv.get("presets") or []
        self.query_one("#presets-meta", Static).update(f"{len(ps)} saved")
        empty = self.query_one("#presets-empty", Static)
        table = self.query_one("#presets-table", DataTable)
        insp = self.query_one("#presets-inspector", VerticalScroll)

        if not ps:
            empty.display = True
            empty.update(
                "[bold]No presets saved yet.[/]\n"
                "[#8a8f9e]A preset remembers a model and how to run it (context, cards, vision, port, access).\n"
                "Press [bold #38a3ff]n[/] to run a setup, or press [bold #38a3ff]p[/] in [bold #38a3ff]2 Installed[/].[/]"
            )
            table.display = False
            insp.display = False
            self._preset_names = []
            self._last_sig = None
            for bid in ("#pre-btn-start", "#pre-btn-edit", "#pre-btn-delete"):
                self.query_one(bid, Button).disabled = True
            return

        empty.display = False
        table.display = True
        insp.display = True
        running_ids = {sn["running"]["id"] for sn in lv.get("snaps") or []}
        models = lv.get("models") or []

        rows_data = []
        sig = []
        for p in ps:
            pname = p["name"]
            if p.get("error"):
                rows_data.append((
                    pname,
                    Text(f"{g.no} error", style="bold #ff5f5f"),
                    pname, "—", "—", "—",
                    Text(str(p["error"]), style="bold #ff5f5f"),
                ))
                sig.append((pname, "err", str(p["error"])))
                continue
            on = p.get("model") in running_ids
            have = any(m["id"] == p.get("model") and not m.get("error") for m in models)
            if on:
                st_txt = Text(f"{g.on} running", style="#00d787")
            elif have:
                st_txt = Text(f"{g.off} ready", style="#8a8f9e")
            else:
                st_txt = Text(f"{g.warn} missing", style="#ffaf00")
            ctx_txt = f"{X.fmt_ctx(int(p.get('context') or 4096))} x{p.get('concurrency') or 1}"
            lay_txt = M.layout_words(X, p) if p.get("layout") not in (None, "one") else "one card"
            acc_txt = f"{'LAN' if p.get('network') else 'local'} :{p.get('port', X.DEFAULT_PORT)}"
            mlbl = " ".join(x for x in app.label_of(app.model_by_id(p.get("model")), p.get("model", "?")) if x)
            rows_data.append((pname, st_txt, pname, ctx_txt, lay_txt, acc_txt, Text(mlbl, style="#d6d8de" if have else "#ffaf00")))
            sig.append((pname, st_txt.plain, ctx_txt, lay_txt, acc_txt, mlbl))

        if sig != self._last_sig:
            cur_name = None
            if self._preset_names and table.row_count and 0 <= table.cursor_row < len(self._preset_names):
                cur_name = self._preset_names[table.cursor_row]
            table.clear()
            for row in rows_data:
                table.add_row(*row[1:], key=row[0])
            self._preset_names = [r[0] for r in rows_data]
            if cur_name in self._preset_names:
                table.move_cursor(row=self._preset_names.index(cur_name))
            self._last_sig = sig

        self._refresh_detail(self._selected_preset())

    def _refresh_detail(self, p: dict | None) -> None:
        if p is None:
            return
        app, g, X = self.app, self.app.g, self.app.X
        is_err = bool(p.get("error"))
        m = None if is_err else app.model_by_id(p.get("model"))
        self.query_one("#pre-btn-start", Button).disabled = is_err or m is None
        self.query_one("#pre-btn-edit", Button).disabled = is_err or m is None
        self.query_one("#pre-btn-delete", Button).disabled = False

        if is_err:
            self.query_one("#presets-detail", Static).update(
                f"[bold #ff5f5f]{g.no} presets/{esc(p['name'])}.json cannot be read: {esc(str(p['error']))}[/]"
            )
            return

        mlbl = esc(app.label_of(m, p.get("model", "?"))[0])
        warn = "" if m else f"   [#ffaf00]{g.warn} not installed[/]"
        runs = (
            f"{X.fmt_ctx(int(p.get('context') or 4096))} context x {p.get('concurrency') or 1} "
            f"chat{'s' if (p.get('concurrency') or 1) != 1 else ''}"
        )
        if p.get("layout") not in (None, "one"):
            runs += f"{' on each card' if p['layout'] == 'replicas' else ''}, {esc(M.layout_words(X, p))}"
        else:
            where = (
                X.card_name(p["card"])
                if p.get("gpus") == 1 and p.get("card")
                else "1 card" if p.get("gpus") == 1
                else f"{p.get('gpus') or 'all'} cards"
            )
            runs += f" on {esc(where)}"
        acc = (
            f"{'network (0.0.0.0)' if p.get('network') else 'this machine only'}  "
            f"port {p.get('port', X.DEFAULT_PORT)}  "
            + (f"[#00d787]{g.ok} API key[/]" if p.get("api_key") else f"[#8a8f9e]{g.dash} no API key[/]")
        )
        lines = [
            f"[bold]{esc(p['name'])}[/]   [#8a8f9e]Model:[/] {mlbl}{warn}",
            f"[#8a8f9e]Runs:[/]   {runs}",
            f"[#8a8f9e]Access:[/] {acc}",
            f"[#8a8f9e]Vision:[/] {esc(str(p.get('vision') or 'off'))}",
        ]
        extra = [
            x for x in (
                f"KV {p['kv']}" if p.get("kv") else "",
                "shared pass" if p.get("shared") else "",
                "n-gram table in RAM" if p.get("ple") == "ram" else "",
                p.get("extra_args") or "",
                f"aliases {', '.join(p['aliases'])}" if p.get("aliases") else "",
            )
            if x
        ]
        if extra:
            lines.append(f"[#8a8f9e]Also:[/]   {esc('  ·  '.join(extra))}")
        if p.get("saved"):
            lines.append(f"[#8a8f9e]Saved:[/]  [#8a8f9e]{esc(str(p['saved']))}[/]")
        self.query_one("#presets-detail", Static).update("\n".join(lines))

    def on_data_table_row_highlighted(self, _event: DataTable.RowHighlighted) -> None:
        self._refresh_detail(self._selected_preset())

    def on_data_table_row_selected(self, _event: DataTable.RowSelected) -> None:
        self._start_selected()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id
        if bid == "pre-btn-start":
            self._start_selected()
        elif bid == "pre-btn-edit":
            self.action_edit_preset()
        elif bid == "pre-btn-delete":
            self.action_delete_preset()
        elif bid == "pre-btn-new":
            self.app.open_wizard()

    def _start_selected(self) -> None:
        p = self._selected_preset()
        if not p:
            return
        if p.get("error"):
            self.app.notify(f"Preset {p['name']} cannot be read: {p['error']}", severity="error")
            return
        m = self.app.model_by_id(p.get("model"))
        if m is None:
            self.app.notify(f"Preset {p['name']}: model {p.get('model')} is not installed", severity="warning")
            return
        self.app.ask_start_preset(p, m)

    def action_edit_preset(self) -> None:
        p = self._selected_preset()
        if not p or p.get("error"):
            return
        m = self.app.model_by_id(p.get("model"))
        if m is None:
            self.app.notify(f"Preset {p['name']}: model {p.get('model')} is not installed", severity="warning")
            return
        self.app.open_wizard(model=m, preset=p)

    def action_delete_preset(self) -> None:
        p = self._selected_preset()
        if p:
            self.app.ask_delete_preset(p)
