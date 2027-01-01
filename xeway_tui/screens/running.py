"""1 Dashboard (Running): servers table, live server detail inspector, and scrollable 1..N XPU grid."""
from __future__ import annotations

import time
from rich.markup import escape as esc
from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widget import Widget
from textual.widgets import Button, DataTable, Sparkline, Static

from .. import model as M
from ..widgets.xpu_grid import XpuGrid


class DashboardPane(Widget):
    """Live overview of running model servers, router status, and all Intel Arc GPUs."""

    BINDINGS = [
        ("s", "stop_server", "Stop"),
        ("r", "restart_server", "Restart"),
        ("e", "edit_server", "Settings"),
        ("l", "open_log", "Log"),
        ("o", "toggle_router", "Router"),
    ]

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._snap_ids: list[str] = []
        self._last_table_sig = None

    def compose(self) -> ComposeResult:
        with Horizontal(classes="section-header"):
            yield Static("SERVERS", classes="section-title")
            yield Static("", id="dash-servers-meta", classes="section-meta")
        yield Static("", id="dash-router-bar")
        with Horizontal(classes="action-bar", id="dash-actions"):
            yield Button("Stop (s)", id="dash-btn-stop", variant="error", compact=True)
            yield Button("Restart (r)", id="dash-btn-restart", variant="warning", compact=True)
            yield Button("Settings (e)", id="dash-btn-edit", variant="primary", compact=True)
            yield Button("Log (l)", id="dash-btn-log", variant="default", compact=True)
            yield Button("Router (o)", id="dash-btn-router", variant="default", compact=True)
        with Vertical(id="dash-servers-pane"):
            yield Static("", id="dash-empty", classes="empty-card")
            table = DataTable(id="dash-server-table", cursor_type="row", zebra_stripes=True)
            yield table
        with Vertical(id="dash-detail"):
            yield Static("", id="dash-detail-top")
            with Horizontal(id="dash-detail-live-row"):
                yield Static("", id="dash-detail-now")
                yield Sparkline([], id="dash-detail-spark")
            yield Static("", id="dash-detail-rest")
        with Horizontal(classes="section-header"):
            yield Static("INTEL ARC XPUS", classes="section-title")
            yield Static("", id="dash-xpus-meta", classes="section-meta")
        with Vertical(id="dash-xpu-section"):
            yield XpuGrid(self.app.g, id="dash-xpu-grid")

    def on_mount(self) -> None:
        table = self.query_one("#dash-server-table", DataTable)
        table.add_columns("State", "Model", "Speed", "Access", "Cards", "Slots", "Up")

    def _selected_snap(self) -> dict | None:
        snaps = self.app.live_view.get("snaps") or []
        if not snaps:
            return None
        table = self.query_one("#dash-server-table", DataTable)
        row_idx = table.cursor_row if table.row_count else 0
        if 0 <= row_idx < len(snaps):
            return snaps[row_idx]
        return snaps[0]

    def focus_primary(self) -> None:
        table = self.query_one("#dash-server-table", DataTable)
        if table.display and table.row_count:
            table.focus()
        else:
            self.query_one("#dash-btn-router", Button).focus()

    def refresh_view(self) -> None:
        app = self.app
        g = app.g
        lv = app.live_view
        snaps = lv.get("snaps") or []
        mets = lv.get("metrics") or {}
        rt = lv.get("router") or {}

        self.query_one("#dash-servers-meta", Static).update(
            f"{len(snaps)} running" if snaps else ("loading…" if not lv.get("loaded") else "idle")
        )
        router_bar = self.query_one("#dash-router-bar", Static)
        if rt.get("on"):
            router_bar.display = True
            dot_col = "#00d787" if rt.get("running") else "#ffaf00"
            dot = g.on if rt.get("running") else g.warn
            router_bar.update(
                f"[{dot_col}]{dot}[/] {esc(rt.get('words', ''))}   [bold #38a3ff]o[/] [#8a8f9e]toggles router[/]"
            )
        else:
            router_bar.display = False

        empty = self.query_one("#dash-empty", Static)
        table = self.query_one("#dash-server-table", DataTable)
        detail = self.query_one("#dash-detail", Vertical)

        if not lv.get("loaded"):
            empty.display = True
            empty.update("[#8a8f9e]Loading live server and GPU telemetry…[/]")
            table.display = False
            detail.display = False
        elif not snaps:
            empty.display = True
            empty.update(
                f"[bold]{g.off} No model servers are running.[/]\n"
                "[#8a8f9e]Press [bold #38a3ff]n[/] to set up a model, [bold #38a3ff]2[/] Installed to start one, "
                "or [bold #38a3ff]4[/] Presets.[/]"
            )
            table.display = False
            detail.display = False
            self._snap_ids = []
            self._last_table_sig = None
        else:
            empty.display = False
            table.display = True
            detail.display = True
            rows_data = []
            sig = []
            for sn in snaps:
                r = sn["running"]
                live = (mets.get(r["port"]) or {}).get("live") or {}
                state = live.get("state") or ("ready" if sn["ready"] else "loading")
                if not sn["ready"]:
                    st_txt = Text(f"{g.warn} loading", style="#ffaf00")
                    spd_txt = Text("—", style="#8a8f9e")
                elif sn["code"] == 401:
                    st_txt = Text(f"{g.warn} auth", style="#ffaf00")
                    spd_txt = Text("API key", style="#ffaf00")
                else:
                    busy = state not in ("idle", "ready")
                    st_txt = Text(f"{g.on} {state}", style="#00d787" if busy else "#38a3ff")
                    tok_s = live.get("tok_s")
                    spd_txt = (
                        Text(f"{tok_s:.1f} t/s", style="bold #00d787")
                        if busy and isinstance(tok_s, (int, float))
                        else Text("idle", style="#8a8f9e")
                    )
                label = app.label_of(app.model_by_id(r["id"]), r["id"])[0]
                where = "LAN" if r["host"] not in ("127.0.0.1", "localhost", "::1") else "local"
                access = f":{r['port']} {where}"
                cards = M.cards_short(app.X, r["cards"])
                par = live.get("parallel")
                slots = f"{live.get('running', 0)}/{par}" if par else "—"
                up = M.fmt_dur(time.time() - r["since"])
                rows_data.append((r["id"], st_txt, label, spd_txt, access, cards, slots, up))
                sig.append((r["id"], st_txt.plain, label, spd_txt.plain, access, cards, slots, up))

            if sig != self._last_table_sig:
                cur_id = None
                if self._snap_ids and table.row_count and 0 <= table.cursor_row < len(self._snap_ids):
                    cur_id = self._snap_ids[table.cursor_row]
                table.clear()
                for row in rows_data:
                    table.add_row(*row[1:], key=row[0])
                self._snap_ids = [r[0] for r in rows_data]
                if cur_id in self._snap_ids:
                    table.move_cursor(row=self._snap_ids.index(cur_id))
                self._last_table_sig = sig

            self._refresh_detail(self._selected_snap(), mets)

        # Toggle server action buttons enabled state
        has_sv = bool(snaps)
        for bid in ("#dash-btn-stop", "#dash-btn-restart", "#dash-btn-edit", "#dash-btn-log"):
            self.query_one(bid, Button).disabled = not has_sv

        # XPU Grid
        cards = lv.get("cards") or []
        src = lv.get("source") or ""
        self.query_one("#dash-xpus-meta", Static).update(
            f"{len(cards)} card{'s' if len(cards) != 1 else ''}" + (f"  ({src})" if src else "")
        )
        owners: dict[str, list[str]] = {}
        for sn in snaps:
            rid = sn["running"]["id"]
            lbl = app.label_of(app.model_by_id(rid), rid)[0]
            for pci in sn["running"]["cards"]:
                owners.setdefault(pci, []).append(lbl)
        xpu_grid = self.query_one("#dash-xpu-grid", XpuGrid)
        xpu_grid.refresh_xpus(cards, owners, app.live, app.ram(), self.size.width or app.size.width)

    def _refresh_detail(self, sn: dict | None, mets: dict) -> None:
        if sn is None:
            return
        app, g, X = self.app, self.app.g, self.app.X
        r = sn["running"]
        st = sn["st"] if isinstance(sn["st"], dict) else {}
        met = mets.get(r["port"]) or {}
        live, eng = met.get("live") or {}, met.get("engine") or {}
        lt = st.get("last_timings") or {}
        act = st.get("activity") or {}
        cc = met.get("conversation_cache") or {}
        m = app.model_by_id(r["id"])
        lbl = esc(app.label_of(m, r["id"])[0])
        meta_bits = []
        if isinstance(eng.get("context"), int):
            meta_bits.append(f"{X.fmt_ctx(eng['context'])} ctx")
        if live.get("parallel"):
            meta_bits.append(f"x{live['parallel']} slots")
        if eng.get("kv"):
            meta_bits.append(f"KV {esc(str(eng['kv']))}")
        if eng.get("version"):
            meta_bits.append(esc(str(eng["version"])))
        self.query_one("#dash-detail-top", Static).update(
            f"[bold]{lbl}[/]   [#8a8f9e]{'  ·  '.join(meta_bits)}[/]"
        )

        state = live.get("state") or "idle"
        now_bits = [f"[#00d787]{esc(state)}[/]" if state != "idle" else f"[#8a8f9e]{esc(state)}[/]"]
        if isinstance(live.get("tok_s"), (int, float)) and state != "idle":
            now_bits.append(f"[bold #38a3ff]{live['tok_s']:.1f} tok/s[/]")
        if live.get("queued"):
            now_bits.append(f"[#ffaf00]{live['queued']} queued[/]")
        self.query_one("#dash-detail-now", Static).update("[#8a8f9e]Live:[/] " + "  ".join(now_bits) + "  ")
        tok_series = [float(v) for v in app.live.series("tok", r["id"]) if isinstance(v, (int, float))]
        spark_w = self.query_one("#dash-detail-spark", Sparkline)
        spark_w.data = tok_series if any(v > 0 for v in tok_series) else []

        rest_lines: list[str] = []
        slots = live.get("slots") or []
        if slots:
            s_bits = []
            for s in slots[:8]:
                held = s.get("held_tokens") or 0
                h_str = f"{held / 1000:.1f}K" if held >= 1000 else str(held)
                sc = "#00d787" if s.get("state") != "idle" else "#8a8f9e"
                s_bits.append(f"[{sc}]\\[{s.get('slot')} {esc(str(s.get('state', '?')))} {h_str}][/]")
            rest_lines.append("[#8a8f9e]Slots:[/] " + "  ".join(s_bits))

        if lt:
            pp, dg = lt.get("prompt_per_second"), lt.get("predicted_per_second")
            l_bits = []
            if isinstance(pp, (int, float)):
                l_bits.append(f"read {lt.get('prompt_n')} tok @ {pp:.0f} t/s")
            if isinstance(dg, (int, float)):
                l_bits.append(f"wrote {lt.get('predicted_n')} @ {dg:.1f} t/s")
            if lt.get("draft_n"):
                pct = 100 * lt.get("draft_n_accepted", 0) / lt["draft_n"]
                l_bits.append(f"[#8a8f9e]drafts {lt.get('draft_n_accepted', 0)}/{lt['draft_n']} ({pct:.0f}%)[/]")
            if l_bits:
                rest_lines.append("[#8a8f9e]Last:[/]  " + "  ".join(l_bits))

        t_bits = [f"{act.get('requests', 0)} requests"]
        if act.get("in_flight"):
            t_bits.append(f"[#00d787]{act['in_flight']} in flight[/]")
        if isinstance(act.get("last_request_at"), (int, float)):
            t_bits.append(f"[#8a8f9e]last {M.fmt_dur(time.time() - act['last_request_at'])} ago[/]")
        if cc.get("prompt_tokens"):
            pct = 100 * cc.get("reused_tokens", 0) / cc["prompt_tokens"]
            t_bits.append(f"[#8a8f9e]cache reuse {pct:.0f}%[/]")
        rest_lines.append("[#8a8f9e]Total:[/] " + ", ".join(t_bits))

        cfg = (m or {}).get("cfg") or {}
        ig, sv = st.get("image_generation"), st.get("vision")
        img = (ig.get("enabled") is True) if isinstance(ig, dict) else (bool(ig) or bool(cfg.get("images")))
        vis = (sv.get("available") is True) if isinstance(sv, dict) else bool(sv)
        cap_bits = [
            f"[{'#00d787' if vis else '#8a8f9e'}]{g.ok if vis else g.dash} vision[/]",
            f"[{'#00d787' if img else '#8a8f9e'}]{g.ok if img else g.dash} images[/]",
            f"[{'#00d787' if cfg.get('api_key') else '#8a8f9e'}]{g.ok if cfg.get('api_key') else g.dash} API key[/]",
        ]
        if r.get("log"):
            from pathlib import Path
            home = str(Path.home())
            log_s = str(r["log"])
            if log_s.startswith(home):
                log_s = "~" + log_s[len(home):]
            cap_bits.append(f"[#8a8f9e]log {esc(log_s)}[/]")
        rest_lines.append("[#8a8f9e]Caps:[/]  " + "   ".join(cap_bits))
        self.query_one("#dash-detail-rest", Static).update("\n".join(rest_lines))

    def on_data_table_row_highlighted(self, _event: DataTable.RowHighlighted) -> None:
        sn = self._selected_snap()
        if sn is not None:
            self._refresh_detail(sn, self.app.live_view.get("metrics") or {})

    def on_data_table_row_selected(self, _event: DataTable.RowSelected) -> None:
        self.action_open_log()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id
        if bid == "dash-btn-stop":
            self.action_stop_server()
        elif bid == "dash-btn-restart":
            self.action_restart_server()
        elif bid == "dash-btn-edit":
            self.action_edit_server()
        elif bid == "dash-btn-log":
            self.action_open_log()
        elif bid == "dash-btn-router":
            self.action_toggle_router()

    def action_stop_server(self) -> None:
        sn = self._selected_snap()
        if sn:
            self.app.ask_stop_server(sn["running"])

    def action_restart_server(self) -> None:
        sn = self._selected_snap()
        if sn:
            self.app.ask_restart_server(sn["running"])

    def action_edit_server(self) -> None:
        sn = self._selected_snap()
        if not sn:
            return
        m = self.app.model_by_id(sn["running"]["id"])
        if m is None:
            self.app.notify(
                f"{self.app.name_of(sn['running']['id'])} is not an XeWay config",
                severity="warning",
            )
            return
        self.app.open_wizard(model=m)

    def action_open_log(self) -> None:
        sn = self._selected_snap()
        if sn:
            self.app.open_server_log(sn["running"]["id"])

    def action_toggle_router(self) -> None:
        self.app.ask_router()
