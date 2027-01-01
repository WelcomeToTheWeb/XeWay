"""3 Catalog (Models): searchable 3-column browser (Families › Models › Quants) + rich inspector."""
from __future__ import annotations

from rich.markup import escape as esc
from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widget import Widget
from textual.widgets import Button, DataTable, Input, OptionList, Static
from textual.widgets.option_list import Option

from .. import model as M
from ..theme import sym


def format_model_detail(app, grp: tuple, e: dict | None, t: dict | None) -> str:
    """Render rich markup detail for a family, model build, or quant."""
    g, X = app.g, app.X

    def feature_line(entry: dict) -> str:
        bits = []
        for name, yes in M.features(X, entry):
            col = "#00d787" if yes else "#8a8f9e"
            bits.append(f"[{col}]{g.ok if yes else g.dash} {esc(name)}[/]")
        if entry.get("license"):
            bits.append(f"[#8a8f9e]{esc(str(entry['license']))}[/]")
        return "   ".join(bits)

    if e is None:
        desc = (grp[2].rstrip(".") + ".") if grp[2] else ""
        if desc:
            desc = desc[0].upper() + desc[1:]
        n = len(app.cat.models(grp[0]))
        return f"[bold #38a3ff]{esc(grp[1])}[/]\n{esc(desc)}\n[#8a8f9e]{n} model{'s' if n != 1 else ''}[/]"

    mname = M.model_name(e, grp[1])
    if t is None:
        about = e.get("about") or ""
        repo = e.get("repo") or e.get("source") or (e.get("native_pack") or {}).get("repo")
        source = f"huggingface.co/{repo}" if repo else "local artifact"
        max_ctx = X.fmt_ctx(e.get("max_ctx", 1048576))
        lines = [f"[bold #38a3ff]{esc(mname)}[/]   [#8a8f9e]{esc(grp[1])}[/]"]
        if about:
            lines.append(esc(about))
        lines.append(feature_line(e))
        lines.append(f"[#8a8f9e]{esc(source)}   max context {esc(max_ctx)}[/]")
        return "\n".join(lines)

    if t.get("planned"):
        about = t.get("about") or "planned for a future native pack"
        return (
            f"[bold #38a3ff]{esc(t['label'])}[/]   {esc(mname)}   [#8a8f9e]planned[/]\n"
            f"[#8a8f9e]{esc(about)}[/]\n"
            f"{feature_line(e)}"
        )

    ft = app.fit_of(e, t)
    state, sst = M.installed_state(t)
    st_col = {"ok": "#00d787", "warn": "#ffaf00", "bad": "#ff5f5f"}.get(sst, "#8a8f9e")
    fit_col = {"ok": "#00d787", "warn": "#ffaf00", "bad": "#ff5f5f"}.get(ft["style"], "#d6d8de")
    about = t.get("about") or ""
    lines = [
        f"[bold #38a3ff]{esc(t['label'])}[/]   {esc(mname)}" + (f"   [#8a8f9e]{esc(about)}[/]" if about else ""),
        f"[#8a8f9e]Download[/] {t['download'] / 1e9:.1f} GB   "
        f"[#8a8f9e]in memory[/] {M.fmt_bytes(t.get('resident'))}   "
        f"[{st_col}]{g.on if t.get('config') else g.off} {esc(state)}[/]",
        f"[{fit_col}]{sym(g, ft['sym'])} {esc(ft['words'])}[/]",
        feature_line(e),
    ]
    if t.get("config"):
        lines.append(f"[#8a8f9e]configs/{esc(t['config'])}.json[/]")
    return "\n".join(lines)


class CatalogPane(Widget):
    """3-column model catalog: Families › Models › Quants with live filter and fit badges."""

    BINDINGS = [
        ("/", "focus_filter", "Filter"),
        ("i", "install_quant", "Install"),
        ("r", "refresh_quants", "Refresh"),
        ("left", "prev_col", "Prev Pane"),
        ("right", "next_col", "Next Pane"),
    ]

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._groups: list[tuple] = []
        self._models: list[dict] = []
        self._quants: list[dict] = []
        self._selected_group_key: str | None = None
        self._selected_family: str | None = None
        self._last_groups_sig = None
        self._last_models_sig = None
        self._last_quants_sig = None
        self._filter_text: str = ""

    def compose(self) -> ComposeResult:
        with Horizontal(classes="section-header"):
            yield Static("MODEL CATALOG", classes="section-title")
            yield Static("", id="cat-meta", classes="section-meta")
        with Horizontal(id="catalog-filter-row"):
            yield Input(placeholder="Filter families, publishers, or quants (/)…", id="catalog-filter", compact=True)
            yield Button("Set up (Enter)", id="cat-btn-setup", variant="primary", compact=True)
            yield Button("Install (i)", id="cat-btn-install", variant="success", compact=True)
            yield Button("Refresh (r)", id="cat-btn-refresh", variant="default", compact=True)
        with Horizontal(id="catalog-columns"):
            with Vertical(classes="catalog-col", id="col-families"):
                yield Static("FAMILIES", classes="col-header")
                yield OptionList(id="cat-families", classes="catalog-list")
            with Vertical(classes="catalog-col", id="col-models"):
                yield Static("MODELS", classes="col-header")
                yield OptionList(id="cat-models", classes="catalog-list")
            with Vertical(classes="catalog-col", id="col-quants"):
                yield Static("QUANTS", classes="col-header", id="cat-quants-head")
                yield Static("", id="cat-quants-status")
                yield DataTable(id="cat-quants", cursor_type="row", zebra_stripes=True)
        with VerticalScroll(id="catalog-inspector"):
            yield Static("", id="cat-detail")

    def on_mount(self) -> None:
        qt = self.query_one("#cat-quants", DataTable)
        qt.add_columns("Fit", "Quant", "Size", "State", "Placement")
        self.refresh_view()

    def focus_primary(self) -> None:
        self.query_one("#cat-families", OptionList).focus()

    def current_crumb(self) -> str:
        g = self.app.g
        parts = ["Catalog"]
        grp = self._current_group()
        if grp:
            parts.append(grp[1])
            e = self._current_model()
            if e:
                parts.append(M.model_name(e, grp[1]))
        return f" {g.right} ".join(parts)

    def _current_group(self) -> tuple | None:
        if not self._groups:
            return None
        ol = self.query_one("#cat-families", OptionList)
        idx = ol.highlighted if ol.highlighted is not None else 0
        if 0 <= idx < len(self._groups):
            return self._groups[idx]
        return self._groups[0]

    def _current_model(self) -> dict | None:
        if not self._models:
            return None
        ol = self.query_one("#cat-models", OptionList)
        idx = ol.highlighted if ol.highlighted is not None else 0
        if 0 <= idx < len(self._models):
            return self._models[idx]
        return self._models[0]

    def _current_quant(self) -> dict | None:
        if not self._quants:
            return None
        qt = self.query_one("#cat-quants", DataTable)
        idx = qt.cursor_row if qt.row_count else 0
        if 0 <= idx < len(self._quants):
            return self._quants[idx]
        return self._quants[0]

    def refresh_view(self, force: bool = False) -> None:
        app, g, X = self.app, self.app.g, self.app.X
        flt = self._filter_text.strip().lower()
        all_groups = app.cat.groups()
        inst = app.installed_by_group()

        groups = []
        for grp in all_groups:
            gk, gtitle, gdesc = grp
            if not flt:
                groups.append(grp)
                continue
            if flt in gtitle.lower() or flt in (gdesc or "").lower():
                groups.append(grp)
                continue
            # Also match if any model or cached quant under this group matches
            ms = app.cat.models(gk)
            if any(flt in (v.get("title") or "").lower() or flt in M.model_name(v, gtitle).lower() for v in ms):
                groups.append(grp)

        g_sig = [(gk, gt, inst.get(gk, 0)) for gk, gt, _ in groups]
        if force or g_sig != self._last_groups_sig:
            prev_gk = self._selected_group_key
            self._groups = groups
            ol = self.query_one("#cat-families", OptionList)
            ol.clear_options()
            for gk, gt, _ in groups:
                badge = f"  [green]{inst[gk]}[/]" if inst.get(gk) else ""
                ol.add_option(Option(f"{esc(gt)}{badge}", id=gk))
            if groups:
                idx = next((i for i, (gk, _, _) in enumerate(groups) if gk == prev_gk), 0)
                ol.highlighted = idx
                self._selected_group_key = groups[idx][0]
            else:
                self._selected_group_key = None
            self._last_groups_sig = g_sig

        grp = self._current_group()
        self.query_one("#cat-meta", Static).update(
            f"{len(groups)} families" + (f"  (filter: {self._filter_text})" if flt else "")
        )
        if grp is None:
            self._models, self._quants = [], []
            self.query_one("#cat-models", OptionList).clear_options()
            self.query_one("#cat-quants", DataTable).clear()
            self.query_one("#cat-detail", Static).update("[#8a8f9e]No catalog families match the filter.[/]")
            self._update_buttons(None, None)
            return

        gk, gtitle, _ = grp
        all_vs = app.cat.models(gk)
        vs = (
            all_vs
            if not flt or flt in gtitle.lower()
            else [v for v in all_vs if flt in (v.get("title") or "").lower() or flt in M.model_name(v, gtitle).lower()]
        ) or all_vs

        m_sig = []
        for v in vs:
            mark = sum(
                1 for m in app.live_view.get("models") or []
                if not m.get("error") and (X.family_of(m) or {}).get("family") == v["family"]
            )
            m_sig.append((v["family"], M.model_name(v, gtitle), mark))

        if force or m_sig != self._last_models_sig or gk != self._selected_group_key:
            self._selected_group_key = gk
            prev_fam = self._selected_family
            self._models = vs
            mol = self.query_one("#cat-models", OptionList)
            mol.clear_options()
            for fam, mname, mark in m_sig:
                dot = f"  [green]{g.on}[/]" if mark else ""
                mol.add_option(Option(f"{esc(mname)}{dot}", id=fam))
            if vs:
                idx = next((i for i, v in enumerate(vs) if v["family"] == prev_fam), 0)
                mol.highlighted = idx
                self._selected_family = vs[idx]["family"]
            else:
                self._selected_family = None
            self._last_models_sig = m_sig

        e = self._current_model()
        self._refresh_quants(grp, e, force=force)

    def _refresh_quants(self, grp: tuple, e: dict | None, force: bool = False) -> None:
        app, g = self.app, self.app.g
        q_status = self.query_one("#cat-quants-status", Static)
        qt = self.query_one("#cat-quants", DataTable)

        if e is None:
            self._quants = []
            qt.clear()
            q_status.display = False
            self.query_one("#cat-detail", Static).update(format_model_detail(app, grp, None, None))
            self._update_buttons(None, None)
            return

        q = app.cat.quants(e)
        sizes = q.get("sizes") or []
        flt = self._filter_text.strip().lower()
        if flt and flt not in grp[1].lower() and flt not in M.model_name(e, grp[1]).lower():
            filtered = [t for t in sizes if flt in t.get("label", "").lower() or flt in (t.get("about") or "").lower()]
            if filtered:
                sizes = filtered

        if q["state"] == "loading" and not sizes:
            q_status.display = True
            q_status.update("[#8a8f9e]Loading quantizations from Hugging Face…[/]")
            qt.display = False
            self._quants = []
            self._last_quants_sig = ("loading", e["family"])
        elif q["state"] == "error" and not sizes:
            q_status.display = True
            q_status.update(f"[bold #ff5f5f]{g.no} {esc(q['err'])}[/]\n[#8a8f9e]Press [bold #38a3ff]r[/] to retry.[/]")
            qt.display = False
            self._quants = []
            self._last_quants_sig = ("error", e["family"], q["err"])
        else:
            qt.display = True
            if q["state"] == "error":
                q_status.display = True
                q_status.update(f"[#ffaf00]{g.warn} {esc(q['err'])} (showing cached list)[/]")
            else:
                q_status.display = False

            rows = []
            sig = [e["family"]]
            for t in sizes:
                if t.get("planned"):
                    rows.append((
                        t["label"],
                        Text(g.dash, style="#8a8f9e"),
                        Text(t["label"], style="#8a8f9e"),
                        Text("—", style="#8a8f9e"),
                        Text("planned", style="#8a8f9e"),
                        Text("planned", style="#8a8f9e"),
                    ))
                    sig.append((t["label"], "planned"))
                    continue
                ft = app.fit_of(e, t)
                fit_col = {"ok": "#00d787", "warn": "#ffaf00", "bad": "#ff5f5f"}.get(ft["style"], "#d6d8de")
                st_label, st_style = M.installed_state(t)
                st_col = {"ok": "#00d787", "warn": "#ffaf00"}.get(st_style, "#8a8f9e")
                rows.append((
                    t["label"],
                    Text(sym(g, ft["sym"]), style=fit_col),
                    Text(t["label"], style="#d6d8de"),
                    Text(f"{t['download'] / 1e9:.1f} GB", style="#8a8f9e"),
                    Text(st_label, style=st_col),
                    Text(ft["short"], style=fit_col),
                ))
                sig.append((t["label"], ft["short"], st_label, int(t["download"] // 1e8)))

            if force or sig != self._last_quants_sig:
                prev_lbl = self._current_quant()["label"] if self._quants else None
                self._quants = list(sizes)
                qt.clear()
                for row in rows:
                    qt.add_row(*row[1:], key=row[0])
                if prev_lbl:
                    idx = next((i for i, t in enumerate(self._quants) if t["label"] == prev_lbl), 0)
                    if qt.row_count:
                        qt.move_cursor(row=idx)
                self._last_quants_sig = sig

        self._refresh_inspector()

    def _refresh_inspector(self) -> None:
        grp = self._current_group()
        if grp is None:
            return
        e = self._current_model()
        focused = self.app.focused
        qt = self.query_one("#cat-quants", DataTable)
        t = self._current_quant() if (focused is qt or self._quants) else None
        if focused is self.query_one("#cat-families", OptionList):
            detail = format_model_detail(self.app, grp, None, None)
        elif focused is self.query_one("#cat-models", OptionList):
            detail = format_model_detail(self.app, grp, e, None)
        else:
            detail = format_model_detail(self.app, grp, e, t)
        self.query_one("#cat-detail", Static).update(detail)
        self._update_buttons(e, self._current_quant())

    def _update_buttons(self, e: dict | None, t: dict | None) -> None:
        can_use = e is not None and t is not None and not t.get("planned")
        self.query_one("#cat-btn-setup", Button).disabled = not can_use
        self.query_one("#cat-btn-install", Button).disabled = not can_use
        self.query_one("#cat-btn-refresh", Button).disabled = e is None

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "catalog-filter":
            self._filter_text = event.value
            self.refresh_view(force=True)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "catalog-filter":
            self.query_one("#cat-quants", DataTable).focus()

    def on_option_list_option_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        if event.option_list.id == "cat-families":
            self._last_models_sig = None
            self._last_quants_sig = None
            self.refresh_view()
        elif event.option_list.id == "cat-models":
            self._last_quants_sig = None
            grp = self._current_group()
            if grp:
                self._refresh_quants(grp, self._current_model(), force=True)

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        if event.option_list.id == "cat-families":
            self.query_one("#cat-models", OptionList).focus()
        elif event.option_list.id == "cat-models":
            self.query_one("#cat-quants", DataTable).focus()

    def on_data_table_row_highlighted(self, _event: DataTable.RowHighlighted) -> None:
        self._refresh_inspector()

    def on_data_table_row_selected(self, _event: DataTable.RowSelected) -> None:
        self._setup_selected()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id
        if bid == "cat-btn-setup":
            self._setup_selected()
        elif bid == "cat-btn-install":
            self.action_install_quant()
        elif bid == "cat-btn-refresh":
            self.action_refresh_quants()

    def _setup_selected(self) -> None:
        e, t = self._current_model(), self._current_quant()
        if e is None or t is None:
            return
        if t.get("planned"):
            self.app.notify(f"{t['label']} is planned and not yet available", severity="warning")
            return
        self.app.open_wizard(e=e, t=t)

    def action_focus_filter(self) -> None:
        self.query_one("#catalog-filter", Input).focus()

    def action_install_quant(self) -> None:
        e, t = self._current_model(), self._current_quant()
        if e is None or t is None:
            return
        if t.get("planned"):
            self.app.notify(f"{t['label']} is planned and not yet available", severity="warning")
            return
        self.app.ask_install_quant(e, t)

    def action_refresh_quants(self) -> None:
        e = self._current_model()
        if e is None:
            return
        self.app.cat.quants(e, refresh=True)
        self.app.notify(f"Refreshing {e['title']} from Hugging Face…")
        self.refresh_view(force=True)

    def action_prev_col(self) -> None:
        f = self.app.focused
        if isinstance(f, Input):
            return
        if f is self.query_one("#cat-quants", DataTable):
            self.query_one("#cat-models", OptionList).focus()
        elif f is self.query_one("#cat-models", OptionList):
            self.query_one("#cat-families", OptionList).focus()
        else:
            self.app.focus_nav()

    def action_next_col(self) -> None:
        f = self.app.focused
        if isinstance(f, Input):
            return
        if f is self.query_one("#cat-families", OptionList):
            self.query_one("#cat-models", OptionList).focus()
        elif f is self.query_one("#cat-models", OptionList):
            self.query_one("#cat-quants", DataTable).focus()
