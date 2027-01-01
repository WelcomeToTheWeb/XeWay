"""2 Installed: configured local models, presets, Hub update status, and lifecycle actions."""
from __future__ import annotations

import time
from rich.markup import escape as esc
from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, VerticalScroll
from textual.widget import Widget
from textual.widgets import Button, DataTable, Static

from .. import model as M


class InstalledPane(Widget):
    """Manage installed model configs: start, stop, configure, save preset, check/apply Hub updates, remove."""

    BINDINGS = [
        ("s", "stop_model", "Stop"),
        ("e", "edit_model", "Settings"),
        ("p", "save_preset", "Preset"),
        ("u", "update_model", "Update"),
        ("c", "check_hub", "Check Hub"),
        ("x", "remove_model", "Remove"),
    ]

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._group_ids: list[str] = []
        self._last_sig = None

    def compose(self) -> ComposeResult:
        with Horizontal(classes="section-header"):
            yield Static("INSTALLED MODELS", classes="section-title")
            yield Static("", id="inst-meta", classes="section-meta")
        with Horizontal(classes="action-bar"):
            yield Button("Start (Enter)", id="inst-btn-start", variant="success", compact=True)
            yield Button("Stop (s)", id="inst-btn-stop", variant="error", compact=True)
            yield Button("Settings (e)", id="inst-btn-edit", variant="primary", compact=True)
            yield Button("Preset (p)", id="inst-btn-preset", variant="default", compact=True)
            yield Button("Update (u)", id="inst-btn-update", variant="warning", compact=True)
            yield Button("Check Hub (c)", id="inst-btn-check", variant="default", compact=True)
            yield Button("Remove (x)", id="inst-btn-remove", variant="error", compact=True)
        yield Static("", id="inst-empty", classes="empty-card")
        yield DataTable(id="installed-table", cursor_type="row", zebra_stripes=True)
        with VerticalScroll(id="installed-inspector"):
            yield Static("", id="inst-detail")

    def on_mount(self) -> None:
        table = self.query_one("#installed-table", DataTable)
        table.add_columns("State", "Model", "Context", "Cards", "Access", "Hub")

    def focus_primary(self) -> None:
        table = self.query_one("#installed-table", DataTable)
        if table.display and table.row_count:
            table.focus()
        else:
            self.query_one("#inst-btn-check", Button).focus()

    def _selected_group(self) -> dict | None:
        groups = self.app.installed_groups()
        if not groups:
            return None
        table = self.query_one("#installed-table", DataTable)
        idx = table.cursor_row if table.row_count else 0
        if 0 <= idx < len(groups):
            return groups[idx]
        return groups[0]

    def _updates_bundle(self) -> dict:
        lv = self.app.live_view
        upd = lv.get("updates")
        if upd and (upd.get("loaded") or upd.get("errors")):
            return upd
        return M.read_known_updates(self.app.X)

    def refresh_view(self) -> None:
        app, g, X = self.app, self.app.g, self.app.X
        lv = app.live_view
        groups = app.installed_groups()
        self.query_one("#inst-meta", Static).update(f"{len(groups)} configured")
        empty = self.query_one("#inst-empty", Static)
        table = self.query_one("#installed-table", DataTable)
        insp = self.query_one("#installed-inspector", VerticalScroll)

        if not groups:
            empty.display = True
            empty.update(
                "[bold]No models installed yet.[/]\n"
                "[#8a8f9e]Open [bold #38a3ff]3 Catalog[/] to browse and install a quant, "
                "or press [bold #38a3ff]n[/] to run the guided setup.[/]"
            )
            table.display = False
            insp.display = False
            self._group_ids = []
            self._last_sig = None
            for bid in ("#inst-btn-start", "#inst-btn-stop", "#inst-btn-edit", "#inst-btn-preset",
                        "#inst-btn-update", "#inst-btn-remove"):
                self.query_one(bid, Button).disabled = True
            return

        empty.display = False
        table.display = True
        insp.display = True
        running_ids = {sn["running"]["id"] for sn in lv.get("snaps") or []}
        ub = self._updates_bundle()
        update_rows = ub["rows"]
        record_errors = list(ub["errors"])
        record_loaded = ub["loaded"]

        rows_data = []
        sig = []
        for gr in groups:
            m = gr["base"]
            gid = m["id"]
            if m.get("error"):
                rows_data.append((
                    gid,
                    Text(f"{g.no} error", style="bold #ff5f5f"),
                    gid,
                    "—", "—", "—",
                    Text("unreadable config", style="bold #ff5f5f"),
                ))
                sig.append((gid, "err", str(m.get("error"))))
                continue
            on = bool(gr["ids"] & running_ids)
            st_txt = Text(f"{g.on} running", style="#00d787") if on else Text(f"{g.off} stopped", style="#8a8f9e")
            label = app.label_of(m)[0]
            cfg = m["cfg"]
            ctx_txt = f"{X.fmt_ctx(X.ctx_of(cfg))} x{X.par_of(cfg)}"
            cards_txt = X.cards_words(X.cards_of(cfg))
            acc_txt = f"{'LAN' if X.network_of(cfg) else 'local'} :{X.port_of(cfg)}"

            upd = False
            upd_err = ""
            ids = gr["ids"] | {gid}
            try:
                if record_loaded:
                    upd = any(r.get("config") in ids and r.get("state") == "update" for r in update_rows)
                    upd_err = record_errors[0] if record_errors else ""
                elif record_errors:
                    upd_err = record_errors[0]
                elif hasattr(X, "update_of"):
                    for ident in sorted(ids):
                        found = X.update_of(ident)
                        if not found:
                            continue
                        err = M.update_row_error(X, found)
                        if err:
                            raise ValueError(err)
                        upd = True
                        break
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as ex:
                upd, upd_err = False, str(ex)

            if upd_err:
                hub_txt = Text("record error", style="bold #ff5f5f")
            elif upd:
                hub_txt = Text(f"{g.warn} update", style="#ffaf00")
            else:
                mine = next((s for s in update_rows if s.get("config") in ids), None)
                hub_txt = Text(f"{g.ok} current", style="#00d787") if (mine and mine.get("state") == "current") \
                    else Text("—", style="#8a8f9e")

            rows_data.append((gid, st_txt, label, ctx_txt, cards_txt, acc_txt, hub_txt))
            sig.append((gid, st_txt.plain, label, ctx_txt, cards_txt, acc_txt, hub_txt.plain))

        if sig != self._last_sig:
            cur_id = None
            if self._group_ids and table.row_count and 0 <= table.cursor_row < len(self._group_ids):
                cur_id = self._group_ids[table.cursor_row]
            table.clear()
            for row in rows_data:
                table.add_row(*row[1:], key=row[0])
            self._group_ids = [r[0] for r in rows_data]
            if cur_id in self._group_ids:
                table.move_cursor(row=self._group_ids.index(cur_id))
            self._last_sig = sig

        self._refresh_detail(self._selected_group(), ub)

    def _refresh_detail(self, gr: dict | None, ub: dict | None = None) -> None:
        if gr is None:
            return
        app, g, X = self.app, self.app.g, self.app.X
        lv = app.live_view
        m = gr["base"]
        running_ids = {sn["running"]["id"] for sn in lv.get("snaps") or []}
        is_err = bool(m.get("error"))
        live_ids = sorted(gr["ids"] & running_ids)

        self.query_one("#inst-btn-start", Button).disabled = is_err
        self.query_one("#inst-btn-stop", Button).disabled = is_err or not live_ids
        self.query_one("#inst-btn-edit", Button).disabled = is_err
        self.query_one("#inst-btn-preset", Button).disabled = is_err
        self.query_one("#inst-btn-update", Button).disabled = is_err
        self.query_one("#inst-btn-remove", Button).disabled = False

        if is_err:
            self.query_one("#inst-detail", Static).update(
                f"[bold #ff5f5f]{g.no} configs/{esc(m['id'])}.json: {esc(str(m['error']))}[/]"
            )
            return

        cfg = m["cfg"]
        fam = X.family_of(m)
        status_str = f"[#00d787]{g.on} running[/]" if live_ids else f"[#8a8f9e]{g.off} stopped[/]"
        if live_ids and live_ids[0] != m["id"]:
            tag = app.label_of(app.model_by_id(live_ids[0]))[1]
            if tag:
                status_str += f" [#8a8f9e]as {esc(tag)}[/]"
        lines = [
            f"[bold]{esc(app.label_of(m)[0])}[/]"
            + ("" if fam else " [#8a8f9e](not in catalog)[/]")
            + f"   {status_str}",
        ]
        runs = (
            f"{X.fmt_ctx(X.ctx_of(cfg))} context x {X.par_of(cfg)} chat{'s' if X.par_of(cfg) != 1 else ''}"
            f" on {esc(X.cards_words(X.cards_of(cfg)))}"
        )
        kv_arg = X.arg_of(cfg, "--kv")
        if kv_arg:
            runs += f"   KV {esc(str(kv_arg))}"
        if hasattr(X, "ple_mode") and X.ple_mode(cfg) == "ram":
            runs += "   n-gram table in RAM"
        lines.append(f"[#8a8f9e]Runs:[/]    {runs}")
        acc = (
            f"{'network (0.0.0.0)' if X.network_of(cfg) else 'this machine only'}  "
            f"port {X.port_of(cfg)}  "
            + (f"[#00d787]{g.ok} API key[/]" if cfg.get("api_key") else f"[#8a8f9e]{g.dash} no API key[/]")
        )
        lines.append(f"[#8a8f9e]Access:[/]  {acc}")
        vm = X.vision_mode(cfg)
        lines.append(
            f"[#8a8f9e]Has:[/]     [{'#00d787' if vm != 'off' else '#8a8f9e'}]"
            f"{g.ok if vm != 'off' else g.dash} {esc(vm) if vm != 'off' else 'no'} vision[/]   "
            f"[{'#00d787' if cfg.get('images') else '#8a8f9e'}]"
            f"{g.ok if cfg.get('images') else g.dash} image gen[/]"
        )
        presets = [p["name"] for p in lv.get("presets") or [] if not p.get("error") and p.get("model") in gr["ids"]]
        if presets:
            lines.append(f"[#8a8f9e]Presets:[/] {esc(', '.join(presets))}")
        else:
            lines.append("[#8a8f9e]Presets:[/] [#8a8f9e]none yet  ([bold #38a3ff]p[/] saves current settings)[/]")

        if hasattr(X, "known_updates"):
            ub = ub or self._updates_bundle()
            ku = ub["ku"]
            update_rows = ub["rows"]
            record_errors = list(ub["errors"])
            ids = gr["ids"] | {m["id"]}
            u = next((r for ident in sorted(ids) for r in update_rows
                      if r.get("config") == ident and r.get("state") == "update"), None)
            upd_text = ""
            if u is not None:
                try:
                    upd_text = X.update_words(u).split(": ", 1)[-1]
                except (OSError, ValueError, KeyError, TypeError, AttributeError) as ex:
                    record_errors.append(str(ex))
                    u = None
            mine = next((s for s in update_rows if s.get("config") in ids), None)
            checked = ku.get("checked")
            ago = (
                f" {X.fmt_dur(time.time() - checked)} ago"
                if isinstance(checked, (int, float)) and not isinstance(checked, bool)
                else ""
            )
            record_errors = list(dict.fromkeys(record_errors))
            hub_bits = []
            if u:
                hub_bits.append(f"[#ffaf00]{g.warn} update available:[/] {esc(upd_text)}  [bold #38a3ff]u[/] update")
            elif mine and mine.get("state") == "current":
                hub_bits.append(f"[#00d787]{g.ok} up to date (checked{esc(ago)})[/]  [bold #38a3ff]c[/] check")
            elif not record_errors:
                hub_bits.append(f"[#8a8f9e]{'not checked' if not ku else 'unknown'}[/]  [bold #38a3ff]c[/] check Hub")
            if record_errors:
                hub_bits.append("[bold #ff5f5f]update record error; state unknown[/]")
            lines.append("[#8a8f9e]Hub:[/]     " + " | ".join(hub_bits))
            if record_errors:
                path = getattr(X, "UPDATES_FILE", "updates.json")
                detail = "; ".join(record_errors)
                if str(path) not in detail:
                    detail = f"{path}: {detail}"
                lines.append(f"[bold #ff5f5f]{esc(detail)}; state unknown[/]")

        self.query_one("#inst-detail", Static).update("\n".join(lines))

    def on_data_table_row_highlighted(self, _event: DataTable.RowHighlighted) -> None:
        self._refresh_detail(self._selected_group())

    def on_data_table_row_selected(self, _event: DataTable.RowSelected) -> None:
        self._start_selected()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id
        if bid == "inst-btn-start":
            self._start_selected()
        elif bid == "inst-btn-stop":
            self.action_stop_model()
        elif bid == "inst-btn-edit":
            self.action_edit_model()
        elif bid == "inst-btn-preset":
            self.action_save_preset()
        elif bid == "inst-btn-update":
            self.action_update_model()
        elif bid == "inst-btn-check":
            self.action_check_hub()
        elif bid == "inst-btn-remove":
            self.action_remove_model()

    def _start_selected(self) -> None:
        gr = self._selected_group()
        if gr and not gr["base"].get("error"):
            self.app.ask_start_model(gr["base"])

    def action_stop_model(self) -> None:
        gr = self._selected_group()
        if not gr or gr["base"].get("error"):
            return
        sv = next((sn["running"] for sn in self.app.live_view.get("snaps") or [] if sn["running"]["id"] in gr["ids"]), None)
        if sv is None:
            self.app.notify(f"{self.app.X.model_label(gr['base'])[0]} is not running")
        else:
            self.app.ask_stop_server(sv)

    def action_edit_model(self) -> None:
        gr = self._selected_group()
        if gr and not gr["base"].get("error"):
            self.app.open_wizard(model=gr["base"])

    def action_save_preset(self) -> None:
        gr = self._selected_group()
        if gr and not gr["base"].get("error"):
            self.app.ask_save_preset(gr["base"])

    def action_update_model(self) -> None:
        gr = self._selected_group()
        if not gr or gr["base"].get("error"):
            return
        sv = next((sn["running"] for sn in self.app.live_view.get("snaps") or [] if sn["running"]["id"] in gr["ids"]), None)
        self.app.ask_update_model(gr["base"], gr, sv)

    def action_check_hub(self) -> None:
        self.app.check_hub_updates()

    def action_remove_model(self) -> None:
        gr = self._selected_group()
        if gr:
            self.app.ask_remove_model(gr["base"], gr["layouts"])
