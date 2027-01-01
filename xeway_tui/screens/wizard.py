"""Unified 11-step Setup & Settings Wizard screen (used for both new installs and editing existing models/presets)."""
from __future__ import annotations

from rich.markup import escape as esc
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import Screen
from textual.widgets import (
    Button,
    Checkbox,
    Footer,
    Input,
    ListItem,
    ListView,
    OptionList,
    Select,
    Static,
    TabbedContent,
    TabPane,
)
from textual.widgets.option_list import Option

from .. import model as M
from ..theme import sym
from ..widgets.header import JobBanner, TopBar

STEP_INTRO = {
    "family": "Choose a model family.",
    "model": "Choose a publisher or build.",
    "quant": "Choose a quantization.",
    "cards": "Choose GPU placement and multi-card layout.",
    "params": "Configure context length, concurrent chats, and memory placement.",
    "options": "Configure engine switches and review their accuracy impact.",
    "vision": "Configure image and video input support.",
    "images": "Configure image generation beside chat.",
    "access": "Configure network access, port, API key, and aliases.",
    "review": "Review all settings. Trade-offs are marked (⚡ faster, ↔ trade-off). Select any row to jump and edit.",
    "finish": "Review the execution plan and confirm.",
}

LAYOUT_HELP = {
    "replicas": "Full copy on each card behind one server; scales concurrent chats with card count.",
    "split": "Splits layers across cards for larger models or more context. Adjust split points on Parameters.",
    "helper": "Runs on one card with a second card caching extra experts.",
    "tensor": "Splits every layer across each pair of cards for faster decode; no image generation.",
}


class WizardScreen(Screen):
    """Full-screen unified 11-step wizard with a clickable step rail."""

    BINDINGS = [
        ("escape", "step_back", "Back"),
        ("ctrl+x", "ask_leave", "Leave Setup"),
        ("question_mark", "show_help", "Help"),
        ("c", "cycle_cards", "Cycle cards"),
    ]

    def check_action(self, action: str, parameters: tuple) -> bool | None:
        """C cycles the cards only on the Cards step of a multi-card machine; every other binding stays."""
        if action == "cycle_cards":
            wz = getattr(self, "wz", None)
            return bool(wz is not None and wz.name == "cards" and len(wz.cards) > 1)
        return True

    def __init__(self, wizard: M.Wizard, **kwargs):
        super().__init__(**kwargs)
        self.wz = wizard
        self._suppress = False
        self._quant_sig = None
        self._option_payloads: dict[str, object] = {}
        self._render_seq = 0
        self._custom_ctx_err = ""
        self._custom_par_err = ""

    def compose(self) -> ComposeResult:
        yield TopBar(self.app.version, self.app.g, id="wiz-topbar")
        yield JobBanner(id="wiz-job-banner")
        with Horizontal(id="wiz-shell"):
            with Vertical(id="wiz-rail"):
                yield Static("SETUP STEPS", id="wiz-rail-title")
                yield ListView(
                    *[
                        ListItem(Static(M.STEP_TITLE[step], id=f"wstep-lbl-{i}"), id=f"wstep-{i}")
                        for i, step in enumerate(M.STEPS)
                    ],
                    initial_index=self.wz.step,
                    id="wiz-step-list",
                )
            with Vertical(id="wiz-main"):
                yield Static("", id="wiz-step-head")
                yield Static("", id="wiz-step-intro")
                yield VerticalScroll(id="wiz-body")
                with Vertical(id="wiz-fit-panel"):
                    yield Static("", id="wiz-fit-head")
                    with Horizontal(id="wiz-fit-vram-row"):
                        yield Static("VRAM", id="wiz-fit-vram-label")
                        yield Static("", id="wiz-fit-vram-bar")
                        yield Static("", id="wiz-fit-vram-val")
                    with Horizontal(id="wiz-fit-ram-row"):
                        yield Static("RAM", id="wiz-fit-ram-label")
                        yield Static("", id="wiz-fit-ram-bar")
                        yield Static("", id="wiz-fit-ram-val")
                    yield Static("", id="wiz-fit-words")
                yield Static("", id="wiz-error")
                yield Static("", id="wiz-help")
                with Horizontal(id="wiz-footer-bar"):
                    yield Button("← Back (Esc)", id="wiz-btn-back", variant="default", compact=True)
                    yield Button("Use Recommended", id="wiz-btn-rec", variant="default", compact=True)
                    yield Button("Retry Hub", id="wiz-btn-retry", variant="warning", compact=True)
                    yield Button("Leave (Ctrl+X)", id="wiz-btn-leave", variant="error", compact=True)
                    yield Button("Continue ›", id="wiz-btn-next", variant="primary", compact=True)
        yield Footer()

    async def on_mount(self) -> None:
        await self._render_all()
        self._poll_timer = self.set_interval(0.4, self._poll_wizard_state)

    def on_unmount(self) -> None:
        timer = getattr(self, "_poll_timer", None)
        if timer is not None:
            timer.stop()

    async def _poll_wizard_state(self) -> None:
        if not self.is_mounted:
            return
        self._refresh_chrome()
        if self.wz.name == "quant" and self.wz.e is not None:
            q = self.app.cat.quants(self.wz.e)
            sig = (q.get("state"), len(q.get("sizes") or []), q.get("err"))
            if sig != self._quant_sig:
                await self._render_step_body()

    def _refresh_chrome(self) -> None:
        wz = self.wz
        g = self.app.g
        what = (
            f"preset {wz.preset_name}" if wz.preset_name
            else "settings" if wz.m is not None and wz.t is None
            else "new model"
        )
        crumb = f"Setup {g.right} {what}"
        self.query_one("#wiz-topbar", TopBar).refresh_status(crumb, self.app.live_view, self.size.width or 80)
        label, prog, started = self.app.jobs.state()
        self.query_one("#wiz-job-banner", JobBanner).refresh_job(label, prog, started)

    def _can_jump_to(self, idx: int) -> bool:
        step = M.STEPS[idx]
        if self.wz.skipped(step):
            return False
        if self.wz.m is not None:
            return True
        if idx <= self.wz.step:
            return True
        if step == "model" and self.wz.e is not None:
            return True
        if step == "quant" and self.wz.e is not None:
            return True
        if self.wz.e is not None and self.wz.t is not None:
            return True
        return False

    def _render_rail(self) -> None:
        wz, g = self.wz, self.app.g
        lv = self.query_one("#wiz-step-list", ListView)
        self._suppress = True
        try:
            for i, step in enumerate(M.STEPS):
                skip = wz.skipped(step)
                title = M.STEP_TITLE[step]
                summary = ""
                item = self.query_one(f"#wstep-{i}", ListItem)
                item.remove_class("wiz-step-current", "wiz-step-skip")
                if i == wz.step:
                    prefix = f"{g.cur} "
                    item.add_class("wiz-step-current")
                elif skip:
                    prefix = f"{g.dash} "
                    summary = "n/a"
                    item.add_class("wiz-step-skip")
                elif i < wz.step or wz.m is not None:
                    prefix = f"[#00d787]{g.ok}[/] "
                    summary = wz.summary(step)
                else:
                    prefix = f"[#8a8f9e]{g.off}[/] "
                body = f"{prefix}{esc(title)}"
                if summary:
                    body += f"\n  [#8a8f9e]{esc(summary)}[/]"
                self.query_one(f"#wstep-lbl-{i}", Static).update(body)
            lv.index = wz.step
        finally:
            self._suppress = False

    def _render_header(self) -> None:
        wz, g = self.wz, self.app.g
        n_steps = len([s for s in M.STEPS if not wz.skipped(s)])
        pos = len([s for s in M.STEPS[: wz.step + 1] if not wz.skipped(s)])
        bits = []
        if wz.e is not None:
            gtitle = next((t for gk, t, _ in self.app.cat.groups() if gk == wz.e.get("group")), "")
            if gtitle:
                bits.append(gtitle)
            bits.append(M.model_name(wz.e, gtitle))
        if wz.t is not None:
            bits.append(wz.t["label"])
        elif wz.m is not None:
            bits.append(wz.quant_label())
        where = f" {g.right} ".join(b for b in bits if b)
        self.query_one("#wiz-step-head", Static).update(
            f"[#8a8f9e]Step {pos} of {n_steps}[/]  [bold #38a3ff]{esc(M.STEP_TITLE[wz.name])}[/]"
            + (f"   [#8a8f9e]{esc(where)}[/]" if where else "")
        )
        self.query_one("#wiz-step-intro", Static).update(STEP_INTRO[wz.name])

    def _set_error(self, msg: str) -> None:
        self.wz.err = msg
        err_w = self.query_one("#wiz-error", Static)
        hlp_w = self.query_one("#wiz-help", Static)
        if msg:
            err_w.add_class("visible")
            err_w.update(f"{self.app.g.no} {esc(msg)}")
            hlp_w.display = False
        else:
            err_w.remove_class("visible")
            err_w.update("")
            hlp_w.display = True

    def _set_help(self, msg: str) -> None:
        self.query_one("#wiz-help", Static).update(esc(msg))

    async def _render_all(self) -> None:
        self._refresh_chrome()
        self._render_rail()
        self._render_header()
        self._set_error(self.wz.err)
        await self._render_step_body()
        self._render_footer_buttons()
        self.refresh_bindings()               # the footer's keys follow the step (C appears on Cards only)

    def _render_footer_buttons(self) -> None:
        wz, g = self.wz, self.app.g
        step = wz.name
        first_step = wz.step == 0 or all(wz.skipped(s) for s in M.STEPS[: wz.step])
        back_btn = self.query_one("#wiz-btn-back", Button)
        back_btn.label = "← Leave (Esc)" if first_step else "← Back (Esc)"
        back_btn.refresh(layout=True)
        self.query_one("#wiz-btn-rec", Button).display = step == "params"
        q_err = False
        if step == "quant" and wz.e is not None:
            q = self.app.cat.quants(wz.e)
            q_err = q.get("state") == "error"
        self.query_one("#wiz-btn-retry", Button).display = q_err

        nxt = self.query_one("#wiz-btn-next", Button)
        if step == "finish":
            nxt.label = f"{M.finish_word(wz)} {g.right}"
            nxt.variant = "success"
            nxt.display = True
        elif step in ("family", "model", "quant", "cards"):
            nxt.label = f"Select & Continue {g.right}"
            nxt.variant = "primary"
            nxt.display = True
        else:
            nxt.label = f"Continue {g.right}"
            nxt.variant = "primary"
            nxt.display = True
        nxt.refresh(layout=True)

    _FIT_BAR_WIDTH = 24

    def _mem_bar(self, used: float, total: float, col: str) -> str:
        """A text bar of block characters: filled portion in `col`, the rest dim."""
        if not total or total <= 0:
            return f"[#2a2e3a]{'█' * self._FIT_BAR_WIDTH}[/]"
        pct = max(0.0, min(1.0, used / total))
        filled = int(round(pct * self._FIT_BAR_WIDTH))
        return f"[{col}]{'█' * filled}[/][#2a2e3a]{'█' * (self._FIT_BAR_WIDTH - filled)}[/]"

    def _refresh_fit_panel(self) -> None:
        panel = self.query_one("#wiz-fit-panel", Vertical)
        wz, g = self.wz, self.app.g
        # Show on every step where a memory-relevant choice is made.
        if wz.name not in ("cards", "params", "images", "review"):
            panel.remove_class("visible")
            return
        ft = wz.fit_now()
        if ft is None:
            if (wz.e or {}).get("memory_unknown"):
                panel.add_class("visible")
                self.query_one("#wiz-fit-head", Static).update("[#ffaf00]Runtime memory is unmeasured for this family[/]")
                self.query_one("#wiz-fit-vram-row", Horizontal).display = False
                self.query_one("#wiz-fit-ram-row", Horizontal).display = False
                self.query_one("#wiz-fit-words", Static).update("[#8a8f9e]Verify context and concurrency manually.[/]")
            else:
                panel.remove_class("visible")
            return

        panel.add_class("visible")
        tier = ft.get("tier", 0)
        vram = ft.get("vram")
        ram = ft.get("ram")
        vram_used = ft.get("vram_used")
        ram_used = ft.get("ram_used")
        resident = ft.get("resident")
        kv = ft.get("kv")
        over = ft.get("over")

        # Fall back to computing usage from resident/kv/over when the backend
        # does not return vram_used/ram_used directly (older mocks, other backends).
        if not isinstance(vram_used, (int, float)) and isinstance(resident, (int, float)) and isinstance(vram, (int, float)):
            total = resident + (kv if isinstance(kv, (int, float)) else 0)
            if tier == 0:
                vram_used = total
            elif tier == 1:
                vram_used = vram
            elif tier >= 2:
                vram_used = vram
            else:
                vram_used = min(total, vram)
        if not isinstance(ram_used, (int, float)):
            if tier == 1 and isinstance(over, (int, float)):
                ram_used = over
            elif tier >= 2 and isinstance(ram, (int, float)):
                ram_used = ram
            else:
                ram_used = 0

        # Without numeric figures (unmeasured family), fall back to text.
        if not all(isinstance(x, (int, float)) for x in (vram, vram_used)) or not vram:
            self.query_one("#wiz-fit-vram-row", Horizontal).display = False
            self.query_one("#wiz-fit-ram-row", Horizontal).display = False
            head = ft.get("words") or "Memory figures unavailable"
            self.query_one("#wiz-fit-head", Static).update(f"[#ffaf00]{esc(str(head))}[/]")
            self.query_one("#wiz-fit-words", Static).update("")
            return

        GiB = 2 ** 30
        n_cards = wz.fit_gpus()
        cards_word = f"{n_cards} card{'s' if n_cards != 1 else ''}"

        # The fit result's `vram` is already reduced by the reserve (image gen
        # policy, --vram-reserve-mib).  Show the FULL card VRAM as the denominator
        # so the total stays constant, and fold the reserve into the used portion
        # so image gen visibly adds to VRAM instead of shrinking the total.
        reserve = 0
        vram_total = vram
        try:
            need = wz.need()
            if need:
                reserve = need.get("reserve", 0) or 0
            vram_total = wz.host_now().get("vram_use", 0) or vram
        except Exception:
            pass
        if not isinstance(reserve, (int, float)):
            reserve = 0
        if not isinstance(vram_total, (int, float)) or vram_total <= 0:
            vram_total = vram
        display_used = vram_used + reserve
        display_total = vram_total

        # --- VRAM row ---
        vram_pct = display_used / display_total if display_total else 0
        if tier >= 3 or vram_pct > 1.0:
            vram_col = "#ff5f5f"
        elif tier >= 1 or vram_pct > 0.90:
            vram_col = "#ffaf00"
        else:
            vram_col = "#00d787"
        vram_row = self.query_one("#wiz-fit-vram-row", Horizontal)
        vram_row.display = True
        self.query_one("#wiz-fit-vram-bar", Static).update(self._mem_bar(display_used, display_total, vram_col))
        vram_txt = f"[{vram_col}]{display_used / GiB:.1f}[/] [#8a8f9e]/ {display_total / GiB:.0f} GiB[/]"
        if reserve > 0 and wz.f.get("images"):
            img_policy = wz.f.get("img_vram") or "none"
            vram_txt += f"  [#8a8f9e](incl. {reserve / GiB:.1f} GiB img {img_policy})[/]"
        if ram_used and isinstance(ram_used, (int, float)) and ram_used > 0:
            vram_txt += f"  [#ffaf00]+ {ram_used / GiB:.1f} GiB RAM[/]"
        self.query_one("#wiz-fit-vram-val", Static).update(vram_txt)

        # --- RAM spill row (only when something spills) ---
        ram_row = self.query_one("#wiz-fit-ram-row", Horizontal)
        if (isinstance(ram_used, (int, float)) and ram_used > 0
                and isinstance(ram, (int, float)) and ram > 0):
            ram_row.display = True
            ram_col = "#ffaf00" if tier < 2 else "#ff5f5f"
            self.query_one("#wiz-fit-ram-bar", Static).update(self._mem_bar(ram_used, ram, ram_col))
            spill_word = "spill" if tier < 2 else "SSD stream"
            self.query_one("#wiz-fit-ram-val", Static).update(
                f"[{ram_col}]{ram_used / GiB:.1f}[/] [#8a8f9e]/ {ram / GiB:.0f} GiB  {spill_word}[/]"
            )
        else:
            ram_row.display = False

        # --- Header and status line ---
        if ft.get("artifact"):
            self.query_one("#wiz-fit-head", Static).update(
                f"[bold #ffaf00]Artifact byte placement[/]  [#8a8f9e]on {cards_word} (runtime unmeasured)[/]"
            )
        else:
            self.query_one("#wiz-fit-head", Static).update(
                f"[bold #38a3ff]Memory[/]  [#8a8f9e]on {cards_word}[/]"
            )
        fits = wz.fit_ok(ft)
        mark = g.ok if fits and tier == 0 else g.part if fits else g.no
        col = "#00d787" if fits and tier == 0 else "#ffaf00" if fits else "#ff5f5f"
        note = f" {g.dot} {ft['note']}" if ft.get("note") else ""
        self.query_one("#wiz-fit-words", Static).update(f"[{col}]{mark}[/] {esc(str(ft.get('words', '')) + note)}")

    async def _render_step_body(self) -> None:
        wz, g, X, f = self.wz, self.app.g, self.app.X, self.wz.f
        step = wz.name
        self._render_seq += 1
        seq = self._render_seq
        body = self.query_one("#wiz-body", VerticalScroll)
        await body.remove_children()
        if seq != self._render_seq:
            return
        self._option_payloads.clear()
        self._set_help("")
        self._suppress = True

        try:
            if step == "family":
                inst = self.app.installed_by_group()
                ol = OptionList(id="wiz-opt-list")
                for i, (gk, title, note) in enumerate(self.app.cat.groups()):
                    badge = f"  [#00d787]{g.on} {inst[gk]} installed[/]" if inst.get(gk) else ""
                    ol.add_option(Option(f"[bold]{esc(title)}[/]   [#8a8f9e]{esc(note)}[/]{badge}", id=f"fam-{i}"))
                    self._option_payloads[f"fam-{i}"] = i
                body.mount(ol)
                if ol.option_count:
                    ol.highlighted = min(wz.gi, ol.option_count - 1)
                self._set_help("Enter or click selects a model family.")
                self.call_after_refresh(ol.focus)

            elif step == "model":
                gkey, gtitle, _ = self.app.cat.groups()[wz.gi]
                ol = OptionList(id="wiz-opt-list")
                for i, v in enumerate(self.app.cat.models(gkey)):
                    feats = " · ".join(n for n, yes in M.features(X, v)[:4] if yes) or "text only"
                    ol.add_option(
                        Option(f"[bold]{esc(M.model_name(v, gtitle))}[/]   [#8a8f9e]{esc(feats)}[/]", id=f"var-{i}")
                    )
                    self._option_payloads[f"var-{i}"] = (i, v.get("about") or "")
                body.mount(ol)
                if ol.option_count:
                    ol.highlighted = min(wz.vi, ol.option_count - 1)
                self.call_after_refresh(ol.focus)

            elif step == "quant":
                q = self.app.cat.quants(wz.e)
                sizes = q.get("sizes") or []
                self._quant_sig = (q.get("state"), len(sizes), q.get("err"))
                if q["state"] == "loading" and not sizes:
                    body.mount(Static("[#8a8f9e]Loading quantizations from Hugging Face…[/]"))
                elif q["state"] == "error" and not sizes:
                    body.mount(Static(f"[bold #ff5f5f]{g.no} {esc(q['err'])}[/]\n[#8a8f9e]Click Retry Hub below.[/]"))
                else:
                    if q["state"] == "error":
                        body.mount(Static(f"[#ffaf00]{g.warn} {esc(q['err'])} (showing cached list)[/]"))
                    ol = OptionList(id="wiz-opt-list")
                    cur_idx = 0
                    for i, t in enumerate(sizes):
                        oid = f"qty-{i}"
                        if t.get("planned"):
                            ol.add_option(Option(f"[#8a8f9e]{g.dash} {esc(t['label'])} (planned)[/]", id=oid, disabled=True))
                            self._option_payloads[oid] = (t, t.get("about") or "planned for a future native pack")
                            continue
                        ft = self.app.fit_of(wz.e, t)
                        state, _sst = M.installed_state(t)
                        col = {"ok": "#00d787", "warn": "#ffaf00", "bad": "#ff5f5f"}.get(ft["style"], "#d6d8de")
                        lbl = (
                            f"[{col}]{sym(g, ft['sym'])}[/] [bold]{esc(t['label']):<16}[/]  "
                            f"{t['download'] / 1e9:5.1f} GB   [{col}]{esc(ft['short']):<14}[/]  [#8a8f9e]{esc(state)}[/]"
                        )
                        ol.add_option(Option(lbl, id=oid))
                        about = t.get("about") or ""
                        self._option_payloads[oid] = (t, ft["words"] + (f". {about}" if about else ""))
                        if wz.t and t["label"] == wz.t.get("label"):
                            cur_idx = i
                    body.mount(ol)
                    if ol.option_count:
                        ol.highlighted = cur_idx
                    self.call_after_refresh(ol.focus)

            elif step == "cards":
                ol = OptionList(id="wiz-opt-list")
                cur_idx = 0
                for i, opt in enumerate(wz.card_options()):
                    oid = f"crd-{i}"
                    on = (
                        opt["gpus"] == f["gpus"]
                        and (opt["gpus"] != 1 or opt["card"] == f["card"])
                        and (
                            opt["gpus"] == 1
                            or (opt.get("layout", "split") == f["layout"]
                                and (not f.get("cards") or opt.get("cards") == f["cards"]))
                        )
                    )
                    if on:
                        cur_idx = i
                    col = {"ok": "#00d787", "warn": "#ffaf00", "bad": "#ff5f5f"}.get(opt["style"], "#d6d8de")
                    dot = f"[#38a3ff]{g.on}[/]" if on else f"[#8a8f9e]{g.off}[/]"
                    ol.add_option(Option(f"{dot} [bold]{esc(opt['label'])}[/]   [{col}]{esc(opt['note'])}[/]", id=oid))
                    hlp = LAYOUT_HELP.get(opt.get("layout"), "Runs on a single card, leaving other cards free.")
                    if opt.get("cards") and opt["gpus"] > 1 and len(wz.cards) > opt["gpus"]:
                        hlp += " Press C to cycle through every set of those cards."
                    self._option_payloads[oid] = (opt, hlp)
                body.mount(ol)
                if ol.option_count:
                    ol.highlighted = cur_idx
                self.call_after_refresh(ol.focus)

            elif step == "params":
                self._custom_ctx_err = ""
                self._custom_par_err = ""
                preset_ctxs = wz.contexts()
                ctxs = list(preset_ctxs)
                if f["ctx"] not in ctxs:
                    ctxs = sorted(set(ctxs) | {f["ctx"]})
                ctx_sel = Select([(X.fmt_ctx(c), c) for c in ctxs], value=f["ctx"], allow_blank=False, compact=True, id="wf-ctx")

                preset_pars = wz.concurrencies()
                pars = list(preset_pars)
                if f["par"] not in pars:
                    pars = sorted(set(pars) | {f["par"]})

                def par_label(p: int) -> str:
                    if f["layout"] == "replicas":
                        return f"{p} per card ({p * f['gpus']} total)"
                    if f["layout"] == "tensor" and f["gpus"] > 2:
                        return f"{p} per TP pair ({p * (f['gpus'] // 2)} total)"
                    return f"{p} concurrent chat{'s' if p != 1 else ''}"

                par_sel = Select([(par_label(p), p) for p in pars], value=f["par"], allow_blank=False, compact=True, id="wf-par")

                min_c, max_c, max_p = wz.min_ctx(), wz.max_ctx(), wz.max_par()
                ctx_custom = Input(
                    value=X.fmt_ctx(f["ctx"]) if f["ctx"] % 1024 == 0 else str(f["ctx"]),
                    placeholder=f"{X.fmt_ctx(min_c)}–{X.fmt_ctx(max_c)} (e.g. 48k, 96k, 200000)",
                    compact=True,
                    id="wf-ctx-custom",
                )
                par_custom = Input(
                    value=str(f["par"]),
                    placeholder=f"1..{max_p}",
                    compact=True,
                    id="wf-par-custom",
                )
                use_custom = (f["ctx"] not in preset_ctxs) or (f["par"] not in preset_pars)
                sizing_tabs = TabbedContent(id="wf-sizing-tabs")
                await body.mount(sizing_tabs)
                await sizing_tabs.add_pane(
                    TabPane(
                        "Presets",
                        self._field_row("Context length", ctx_sel),
                        self._field_row("Chats at once", par_sel),
                        id="tab-sizing-presets",
                    )
                )
                await sizing_tabs.add_pane(
                    TabPane(
                        "Custom",
                        self._field_row("Context length", ctx_custom),
                        self._field_row("Chats at once", par_custom),
                        Static(self._custom_sizing_hint(), id="wf-custom-status"),
                        id="tab-sizing-custom",
                    )
                )
                sizing_tabs.active = "tab-sizing-custom" if use_custom else "tab-sizing-presets"

                kvs, kv_why = wz.kv_modes() if hasattr(wz, "kv_modes") else (wz.kv_choices(), "")
                if len(kvs) > 1:
                    kv_labels = getattr(X, "KV_LABEL", {})
                    kv_opts = [
                        (
                            ("default (exact fp16)" if k is None else f"{k} — {kv_labels[k]}" if k in kv_labels else str(k)),
                            "__none__" if k is None else str(k),
                        )
                        for k in kvs
                    ]
                    kv_val = "__none__" if f["kv"] is None or f["kv"] not in kvs else str(f["kv"])
                    body.mount(self._field_row(
                        "KV cache",
                        Select(kv_opts, value=kv_val, allow_blank=False, compact=True, id="wf-kv"),
                    ))
                else:
                    msg = esc(kv_why) if kv_why else "Set by this model family"
                    body.mount(self._field_row("KV cache", Static(f"[#8a8f9e]{msg}[/]")))

                ples = wz.ple_choices()
                if ples:
                    ple_words = getattr(X, "PLE_WORDS", {})
                    ple_cur = f["ple"] or "disk"
                    body.mount(self._field_row(
                        "N-gram table",
                        Select([(ple_words.get(p, p), p) for p in ples], value=ple_cur, allow_blank=False, compact=True, id="wf-ple"),
                    ))

                if f["layout"] == "split" and f["gpus"] > 1:
                    placeholder = "empty = even split (e.g. 20 or 16,32)"
                    body.mount(self._field_row(
                        "Split layer(s)",
                        Input(value=str(f.get("split_at") or ""), placeholder=placeholder, compact=True, id="wf-split"),
                    ))
                    if wz.shared_ok():
                        body.mount(self._field_row("Shared pass", self._toggle(bool(f["shared"]), "wf-shared")))

                if f["layout"] == "helper":
                    mibs = sorted(set(range(2000, 16001, 2000)) | {int(f["helper_mib"])})
                    body.mount(self._field_row(
                        "Helper cache",
                        Select([(f"{v} MiB", v) for v in mibs], value=int(f["helper_mib"]), allow_blank=False, compact=True, id="wf-helper"),
                    ))

                body.mount(self._field_row(
                    "Custom flags",
                    Input(value=f["extra"], placeholder="e.g. --prefill 2048", compact=True, id="wf-extra"),
                ))
                self._set_help("Use Presets or Custom tab for context & concurrency; live VRAM/RAM fit updates below.")
                self.call_after_refresh((ctx_custom if use_custom else ctx_sel).focus)

            elif step == "options":
                opts = wz.options()
                first_sel = None
                for o in opts:
                    cur = f["options"].get(o["key"], o["current"])
                    short, _long = X.ACCURACY.get(o["accuracy"], ("", ""))
                    changed = " *" if cur != o["current"] else ""
                    sel_opts = [(f"{X.option_words(o, v)}  ({short})", repr(v)) for v in o["values"]]
                    sel = Select(sel_opts, value=repr(cur), allow_blank=False, compact=True, id=f"wopt-{o['key']}")
                    sel._opt_spec = o
                    if first_sel is None:
                        first_sel = sel
                    body.mount(self._field_row(f"{o['title']}{changed}", sel))
                self._set_help("Engine switches with accuracy impact ratings (exact, bits, lossy).")
                if first_sel is not None:
                    self.call_after_refresh(first_sel.focus)

            elif step == "vision":
                vchoices = wz.vision_choices()
                vcur = f["vision"] if f["vision"] in vchoices else vchoices[0]
                if vcur != f["vision"]:
                    # Normalize an illegal stored value here, in the render, rather than
                    # relying on the Select's mount-time Changed event to correct it.
                    f["vision"] = vcur
                vis_sel = Select([(v, v) for v in vchoices], value=vcur, allow_blank=False, compact=True, id="wf-vision")
                body.mount(self._field_row("Pictures & video", vis_sel))
                # Video rows are always mounted and shown/hidden in place. Re-rendering the
                # step body on every change used to loop forever: Textual posts Select.Changed
                # when a Select is mounted with an initial value, and mount() is deferred past
                # the _suppress guard, so the re-render re-entered this handler endlessly and
                # the choice flashed in and out.
                vo = f["video"]

                def vselect(options, key, cid):
                    vals = list(options)
                    cur = vo.get(key, options[0])
                    if cur not in vals:
                        vals.append(cur)
                    return Select([(str(x), x) for x in vals], value=cur, allow_blank=False, compact=True, id=cid)

                video_rows = Vertical(
                    self._field_row("Frames / sec", vselect(X.VIDEO_FPS, "fps", "wf-fps")),
                    self._field_row("Max frames", vselect(X.VIDEO_FRAMES, "max_frames", "wf-frames")),
                    self._field_row("Tokens / frame", vselect(X.VIDEO_TOKENS, "frame_tokens", "wf-ftok")),
                    id="wf-video-rows",
                )
                body.mount(video_rows)
                video_rows.display = vcur == "video"
                self._set_help("off: text only. images: image inputs. video: sampled video frames.")
                self.call_after_refresh(vis_sel.focus)

            elif step == "images":
                img_opts = [("off", "__none__")] + [(q, q) for q in X.IMAGE_QUANTS[::-1]]
                img_val = f["images"] or "__none__"
                img_sel = Select(img_opts, value=img_val, allow_blank=False, compact=True, id="wf-images")
                body.mount(self._field_row("Image generation", img_sel))
                vram_choices = list(getattr(X, "IMG_VRAM", ("none", "streamed", "resident")))
                vram_val = f.get("img_vram") or "none"
                if vram_val not in vram_choices:
                    vram_val = vram_choices[0]
                body.mount(self._field_row(
                    "Image VRAM policy",
                    Select([(v, v) for v in vram_choices], value=vram_val, allow_blank=False, compact=True, id="wf-img-vram"),
                ))
                body.mount(self._field_row(
                    "Uncensored build",
                    self._toggle(bool(f["uncensored"]), "wf-uncensored"),
                ))
                self._set_help("Adds POST /v1/images/generations beside chat. VRAM policy applies to all image configs.")
                self.call_after_refresh(img_sel.focus)

            elif step == "access":
                body.mount(self._field_row(
                    "Allow LAN (0.0.0.0)",
                    self._toggle(bool(f["network"]), "wf-network"),
                ))
                port_inp = Input(value=str(f["port"]), max_length=5, compact=True, id="wf-port")
                body.mount(self._field_row("Port (1024-65535)", port_inp))
                body.mount(self._field_row(
                    "Require API key",
                    self._toggle(bool(f["api_key"]), "wf-apikey"),
                ))
                if f["api_key"]:
                    row = Horizontal(
                        Static("API key", classes="wiz-row-label"),
                        Static(f"[bold #38a3ff]{esc(f['key'])}[/]", id="wf-key-val", classes="wiz-row-control"),
                        Button("Regenerate", id="wiz-btn-regen-key", variant="default", compact=True),
                        classes="wiz-row",
                    )
                    body.mount(row)
                body.mount(self._field_row(
                    "Other names (aliases)",
                    Input(value=f["aliases"], placeholder="comma-separated model aliases", compact=True, id="wf-aliases"),
                ))
                self._set_help("Configure bind interface, TCP port, bearer API key, and client aliases.")
                self.call_after_refresh(port_inp.focus)

            elif step == "review":
                trade_map = {t["key"]: t for t in wz.tradeoffs()}
                group_titles = {gk: t for gk, t, _ in self.app.cat.groups()}
                ol = OptionList(id="wiz-opt-list")

                def add_rev(key, label, value, target_step):
                    tr = trade_map.get(key)
                    if tr is None:
                        mark = "   "
                        col = "#d6d8de"
                        hlp = f"Enter jumps to {M.STEP_TITLE[target_step]}."
                    elif tr["lean"] == "speed":
                        mark = f"[#ffaf00]{g.fast}[/]  "
                        col = "#ffaf00"
                        hlp = tr["words"]
                    elif tr["lean"] == "quality":
                        mark = f"[#38a3ff]{g.trade}[/]  "
                        col = "#38a3ff"
                        hlp = tr["words"]
                    else:
                        mark = f"[#ffaf00]{g.trade}[/]  "
                        col = "#ffaf00"
                        hlp = tr["words"]
                    oid = f"rev-{len(self._option_payloads)}"
                    ol.add_option(Option(f"{mark}[bold]{esc(label):<18}[/] [{col}]{esc(str(value))}[/]", id=oid))
                    self._option_payloads[oid] = (target_step, hlp)

                if wz.e is not None:
                    gtitle = group_titles.get(wz.e.get("group", ""), "")
                    if gtitle:
                        add_rev("family", "Family", gtitle, "family")
                    add_rev("model", "Model", M.model_name(wz.e, gtitle), "model")
                if wz.t is not None:
                    add_rev("quant", "Quant", wz.t["label"], "quant")
                elif wz.m is not None:
                    add_rev("quant", "Quant", wz.quant_label(), "quant")
                add_rev("cards", "Cards", wz.summary("cards"), "cards")
                add_rev("ctx", "Context", X.fmt_ctx(f["ctx"]), "params")
                add_rev("par", "Chats at once", str(f["par"]), "params")
                if len(wz.kv_choices()) > 1:
                    add_rev("kv", "KV cache", f["kv"] or "as configured", "params")
                if wz.ple_choices():
                    ple_w = getattr(X, "PLE_WORDS", {}).get(f["ple"] or "disk", f["ple"] or "disk")
                    add_rev("ple", "N-gram table", ple_w, "params")
                opts = wz.options()
                if opts:
                    ch = sum(1 for o in opts if f["options"].get(o["key"], o["current"]) != o["current"])
                    add_rev("options", "Engine options", f"{ch} changed" if ch else "as they are", "options")
                if not wz.skipped("vision"):
                    add_rev("vision", "Vision", f["vision"], "vision")
                if not wz.skipped("images"):
                    add_rev("images", "Image gen", f["images"] or "off", "images")
                add_rev("access", "Access", wz.summary("access"), "access")
                body.mount(ol)
                if ol.option_count:
                    ol.highlighted = 0
                self._set_help("Press Enter on any row to jump directly to that step, or click Continue ›.")
                self.call_after_refresh(ol.focus)

            elif step == "finish":
                plan_lines = []
                for i, (line, st) in enumerate(wz.plan_text(), start=1):
                    col = {"bad": "bold #ff5f5f", "warn": "#ffaf00", "mute": "#8a8f9e"}.get(st, "#d6d8de")
                    plan_lines.append(f"[#8a8f9e]{i}.[/] [{col}]{esc(line)}[/]")
                body.mount(Static("[bold #38a3ff]Execution Plan[/]\n" + "\n".join(plan_lines), id="wiz-plan-box"))
                body.mount(self._field_row("Save as preset", self._toggle(bool(f["save"]), "wf-save")))
                if f["save"]:
                    body.mount(self._field_row(
                        "Preset name",
                        Input(value=f["name"], max_length=48, placeholder="letters, digits, . _ -", compact=True, id="wf-name"),
                    ))
                body.mount(self._field_row("Start server now", self._toggle(bool(f["start"]), "wf-start")))
                self._set_help("Nothing has been written yet. Downloads resume automatically if interrupted.")
                self.query_one("#wiz-btn-next", Button).focus()
        finally:
            self._suppress = False
            self._refresh_fit_panel()

    def _toggle(self, value: bool, cid: str) -> Checkbox:
        return Checkbox("On" if value else "Off", value=value, compact=True, id=cid, classes="wiz-toggle")

    def _field_row(self, label: str, control) -> Horizontal:
        if isinstance(control, Checkbox):
            return Horizontal(Static(label, classes="wiz-row-label"), control, classes="wiz-row")
        control.add_class("wiz-row-control")
        return Horizontal(Static(label, classes="wiz-row-label"), control, classes="wiz-row")

    # ------------------------------------------------------------------ Events
    async def on_list_view_selected(self, event: ListView.Selected) -> None:
        if self._suppress or event.list_view.id != "wiz-step-list":
            return
        iid = event.item.id or ""
        if iid.startswith("wstep-"):
            idx = int(iid.split("-", 1)[1])
            if self._can_jump_to(idx):
                self.wz.goto(M.STEPS[idx])
                await self._render_all()

    def on_option_list_option_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        if event.option_list.id != "wiz-opt-list" or event.option is None:
            return
        oid = event.option.id or ""
        payload = self._option_payloads.get(oid)
        if isinstance(payload, tuple) and len(payload) == 2 and isinstance(payload[1], str):
            self._set_help(payload[1])

    async def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        if event.option_list.id != "wiz-opt-list" or event.option is None:
            return
        await self._apply_option(event.option.id or "")

    async def _apply_option(self, oid: str) -> None:
        wz = self.wz
        payload = self._option_payloads.get(oid)
        if payload is None:
            return
        if oid.startswith("fam-"):
            wz.take_group(int(payload))
            await self._render_all()
        elif oid.startswith("var-"):
            wz.take_model_variant(int(payload[0]))
            await self._render_all()
        elif oid.startswith("qty-"):
            t = payload[0]
            if t.get("planned"):
                self._set_error("That quantization is planned and not yet available.")
                return
            wz.take_quant(t)
            await self._render_all()
        elif oid.startswith("crd-"):
            opt = payload[0]
            if not opt["gpus"]:
                self._set_error(opt["note"] or "No card can run this model.")
                return
            if opt.get("cards") != wz.f.get("cards"):
                wz.f["split_at"] = None
            wz.f["gpus"], wz.f["card"] = opt["gpus"], opt["card"] or wz.f["card"]
            wz.f["cards"] = opt.get("cards") if opt["gpus"] > 1 else None
            wz.f["layout"] = opt.get("layout") or ("split" if opt["gpus"] > 1 else "one")
            rc, rp = wz.recommend_now()
            ft = wz.fit_now()
            if ft is None or not ft.get("ok"):
                wz.f["ctx"], wz.f["par"] = rc, rp
            wz.go(1)
            await self._render_all()
        elif oid.startswith("rev-"):
            target_step = payload[0]
            if not wz.skipped(target_step):
                wz.goto(target_step)
                await self._render_all()

    def _custom_sizing_hint(self) -> str:
        wz, f, X = self.wz, self.wz.f, self.app.X
        errs = [e for e in (self._custom_ctx_err, self._custom_par_err) if e]
        if errs:
            return f"[bold #ff5f5f]{esc(' · '.join(errs))}[/]"
        min_c, max_c, max_p = wz.min_ctx(), wz.max_ctx(), wz.max_par()
        return (
            f"[#8a8f9e]Active: [bold #d6d8de]{f['ctx']:,}[/] tokens ({esc(X.fmt_ctx(f['ctx']))}) "
            f"× [bold #d6d8de]{f['par']}[/] chat{'s' if f['par'] != 1 else ''}   "
            f"(range {esc(X.fmt_ctx(min_c))}–{esc(X.fmt_ctx(max_c))}, 1–{max_p})[/]"
        )

    def _update_custom_status(self) -> None:
        st = self.query("#wf-custom-status").first()
        if st is not None:
            st.update(self._custom_sizing_hint())

    def _sync_custom_inputs(self) -> None:
        f, X = self.wz.f, self.app.X
        prev = self._suppress
        self._suppress = True
        try:
            ci = self.query("#wf-ctx-custom").first()
            if ci is not None:
                ci.value = X.fmt_ctx(f["ctx"]) if f["ctx"] % 1024 == 0 else str(f["ctx"])
            pi = self.query("#wf-par-custom").first()
            if pi is not None:
                pi.value = str(f["par"])
            self._custom_ctx_err = ""
            self._custom_par_err = ""
            self._update_custom_status()
        finally:
            self._suppress = prev

    def on_tabbed_content_tab_activated(self, event: TabbedContent.TabActivated) -> None:
        if self._suppress or event.tabbed_content.id != "wf-sizing-tabs":
            return
        pane_id = event.pane.id if event.pane is not None else ""
        if pane_id == "tab-sizing-custom":
            self._sync_custom_inputs()
        elif pane_id == "tab-sizing-presets":
            self._custom_ctx_err = ""
            self._custom_par_err = ""
            self._set_error("")
            wz, f, X = self.wz, self.wz.f, self.app.X
            prev = self._suppress
            self._suppress = True
            try:
                csel = self.query("#wf-ctx").first()
                if csel is not None:
                    ctxs = sorted(set(wz.contexts()) | {f["ctx"]})
                    csel.set_options([(X.fmt_ctx(c), c) for c in ctxs])
                    csel.value = f["ctx"]
                psel = self.query("#wf-par").first()
                if psel is not None:
                    pars = sorted(set(wz.concurrencies()) | {f["par"]})

                    def par_label(p: int) -> str:
                        if f["layout"] == "replicas":
                            return f"{p} per card ({p * f['gpus']} total)"
                        if f["layout"] == "tensor" and f["gpus"] > 2:
                            return f"{p} per TP pair ({p * (f['gpus'] // 2)} total)"
                        return f"{p} concurrent chat{'s' if p != 1 else ''}"

                    psel.set_options([(par_label(p), p) for p in pars])
                    psel.value = f["par"]
            finally:
                self._suppress = prev

    async def on_select_changed(self, event: Select.Changed) -> None:
        if self._suppress or event.value is Select.NULL:
            return
        wz, f = self.wz, self.wz.f
        sid = event.select.id or ""
        if sid == "wf-ctx":
            f["ctx"] = int(event.value)
            self._sync_custom_inputs()
            self._refresh_fit_panel()
        elif sid == "wf-par":
            f["par"] = int(event.value)
            self._sync_custom_inputs()
            self._refresh_fit_panel()
        elif sid == "wf-kv":
            f["kv"] = None if event.value == "__none__" else str(event.value)
            self._refresh_fit_panel()
        elif sid == "wf-ple":
            f["ple"] = str(event.value)
        elif sid == "wf-helper":
            f["helper_mib"] = int(event.value)
        elif sid.startswith("wopt-"):
            o = getattr(event.select, "_opt_spec", None)
            if o is not None:
                val = next((v for v in o["values"] if repr(v) == str(event.value)), o["current"])
                f["options"][o["key"]] = val
        elif sid == "wf-vision":
            f["vision"] = str(event.value)
            # Show/hide the video rows in place; do NOT re-render the step body here (see
            # the vision step render: a re-render from this handler self-sustains through
            # the Select's mount-time Changed event and flashes the choice in and out).
            rows = self.query("#wf-video-rows").first()
            if rows is not None:
                rows.display = f["vision"] == "video"
        elif sid == "wf-fps":
            f["video"]["fps"] = float(event.value)
        elif sid == "wf-frames":
            f["video"]["max_frames"] = int(event.value)
        elif sid == "wf-ftok":
            f["video"]["frame_tokens"] = int(event.value)
        elif sid == "wf-images":
            f["images"] = None if event.value == "__none__" else str(event.value)
            self._refresh_fit_panel()
        elif sid == "wf-img-vram":
            f["img_vram"] = str(event.value)
            self._refresh_fit_panel()
        self._render_rail()

    async def on_checkbox_changed(self, event: Checkbox.Changed) -> None:
        if self._suppress:
            return
        wz, f = self.wz, self.wz.f
        sid = event.checkbox.id or ""
        event.checkbox.label = "On" if event.value else "Off"
        if sid == "wf-shared":
            f["shared"] = bool(event.value)
        elif sid == "wf-uncensored":
            f["uncensored"] = bool(event.value)
        elif sid == "wf-network":
            f["network"] = bool(event.value)
        elif sid == "wf-apikey":
            f["api_key"] = bool(event.value)
            if f["api_key"] and not f["key"]:
                f["key"] = self.app.X.new_api_key()
            await self._render_step_body()
        elif sid == "wf-save":
            f["save"] = bool(event.value)
            if f["save"] and not f["name"]:
                f["name"] = (wz.t or {}).get("id", (wz.m or {}).get("id", "")).replace("xeway-", "")[:48]
            await self._render_step_body()
            self._render_footer_buttons()
        elif sid == "wf-start":
            f["start"] = bool(event.value)
            await self._render_step_body()
            self._render_footer_buttons()
        self._render_rail()

    def on_input_changed(self, event: Input.Changed) -> None:
        if self._suppress:
            return
        wz, f, X = self.wz, self.wz.f, self.app.X
        iid = event.input.id or ""
        if iid == "wf-ctx-custom":
            val = M.parse_context_input(event.value)
            min_c, max_c = wz.min_ctx(), wz.max_ctx()
            if val is None:
                self._custom_ctx_err = "Context: enter a token count (e.g. 48k, 96k, 200000)"
            elif val < min_c or val > max_c:
                self._custom_ctx_err = f"Context must be {X.fmt_ctx(min_c)}–{X.fmt_ctx(max_c)} ({min_c:,}–{max_c:,})"
            else:
                self._custom_ctx_err = ""
                f["ctx"] = val
                self._set_error("")
                self._refresh_fit_panel()
                self._render_rail()
            self._update_custom_status()
        elif iid == "wf-par-custom":
            val = M.parse_concurrency_input(event.value)
            max_p = wz.max_par()
            if val is None:
                self._custom_par_err = f"Chats at once: enter a whole number 1–{max_p}"
            elif val > max_p:
                self._custom_par_err = f"Chats at once: at most {max_p} for this model"
            else:
                self._custom_par_err = ""
                f["par"] = val
                self._set_error("")
                self._refresh_fit_panel()
                self._render_rail()
            self._update_custom_status()
        elif iid == "wf-extra":
            f["extra"] = event.value
        elif iid == "wf-split":
            pts = [x.strip() for x in event.value.replace(" ", ",").split(",") if x.strip()]
            f["split_at"] = ",".join(pts) or None
        elif iid == "wf-port":
            f["port"] = event.value.strip()
        elif iid == "wf-aliases":
            f["aliases"] = event.value.strip()
        elif iid == "wf-name":
            f["name"] = event.value.strip()

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id
        if bid == "wiz-btn-back":
            await self.action_step_back()
        elif bid == "wiz-btn-leave":
            self.action_ask_leave()
        elif bid == "wiz-btn-rec":
            self.wz.f["ctx"], self.wz.f["par"] = self.wz.recommend_now()
            await self._render_step_body()
            self._render_rail()
        elif bid == "wiz-btn-retry":
            if self.wz.e is not None:
                self.app.cat.quants(self.wz.e, refresh=True)
                await self._render_step_body()
        elif bid == "wiz-btn-regen-key":
            self.wz.f["key"] = self.app.X.new_api_key()
            await self._render_step_body()
        elif bid == "wiz-btn-next":
            await self._advance()

    async def _advance(self) -> None:
        wz = self.wz
        step = wz.name
        self._set_error("")
        if step in ("family", "model", "quant", "cards"):
            ols = list(self.query("#wiz-opt-list"))
            if ols:
                ol = ols[0]
                if ol.highlighted is not None:
                    opt = ol.get_option_at_index(ol.highlighted)
                    if opt is not None and not opt.disabled:
                        await self._apply_option(opt.id or "")
                        return
            return
        if step == "params":
            tabs = self.query("#wf-sizing-tabs").first()
            if tabs is not None and tabs.active == "tab-sizing-custom":
                if self._custom_ctx_err or self._custom_par_err:
                    self._set_error(" · ".join(e for e in (self._custom_ctx_err, self._custom_par_err) if e))
                    return
            if wz.f["ctx"] < wz.min_ctx() or wz.f["ctx"] > wz.max_ctx():
                self._set_error(
                    f"Context must be {self.app.X.fmt_ctx(wz.min_ctx())}–{self.app.X.fmt_ctx(wz.max_ctx())}."
                )
                return
            if wz.f["par"] < 1 or wz.f["par"] > wz.max_par():
                self._set_error(f"Chats at once must be between 1 and {wz.max_par()}.")
                return
            if wz.f.get("split_at"):
                pts = [x.strip() for x in str(wz.f["split_at"]).split(",") if x.strip()]
                if not all(x.isdigit() for x in pts):
                    self._set_error("Split points must be layer numbers such as 16,32.")
                    return
            ft = wz.fit_now()
            if not wz.fit_ok(ft):
                self._set_error(f"{self.app.X.fmt_ctx(wz.f['ctx'])} x {wz.f['par']} does not fit: {ft['words']}")
                return
            wz.go(1)
            await self._render_all()
            return
        if step == "access":
            port = wz.f["port"]
            if not port.isdigit() or not 1024 <= int(port) <= 65535:
                self._set_error("Port must be a number between 1024 and 65535.")
                return
            wz.go(1)
            await self._render_all()
            return
        if step == "finish":
            self._finish()
            return
        wz.go(1)
        await self._render_all()

    def _finish(self) -> None:
        wz = self.wz
        err = wz.check()
        if err:
            self._set_error(err)
            return
        if self.app.jobs.busy:
            self._set_error("Another job is running — wait for it to finish.")
            return
        self.app.finish_wizard(self)

    async def action_step_back(self) -> None:
        wz = self.wz
        if wz.step == 0 or all(wz.skipped(s) for s in M.STEPS[: wz.step]):
            self.action_ask_leave()
            return
        wz.go(-1)
        await self._render_all()

    def action_ask_leave(self) -> None:
        self.app.open_confirm(
            "Leave the setup?",
            ["Nothing has been written yet; choices made here will be discarded."],
            [("leave", "Leave", "warn")],
            lambda choice: self.dismiss(None) if choice == "leave" else None,
        )

    def action_show_help(self) -> None:
        self.app.action_show_help()

    async def action_cycle_cards(self) -> None:
        """C on a multi-card row: walk its cards through every set of that many cards (the row's label follows),
        so any pair or group can be chosen, not only the one `pick` offered first."""
        wz = self.wz
        if wz.name != "cards":
            return
        ols = list(self.query("#wiz-opt-list"))
        if not ols or ols[0].highlighted is None:
            return
        option = ols[0].get_option_at_index(ols[0].highlighted)
        payload = self._option_payloads.get((option.id or "") if option is not None else "")
        opt = payload[0] if isinstance(payload, tuple) else None
        if not opt or not opt.get("cards") or opt["gpus"] < 2:
            return                              # a single-card row: nothing to cycle
        new = wz.cycle_cards(opt["cards"], opt["gpus"])
        if new == opt["cards"]:
            return                              # one combination only
        if new != wz.f.get("cards"):
            wz.f["split_at"] = None             # the split points belonged to the old cards
        wz.f["gpus"], wz.f["cards"] = opt["gpus"], new
        wz.f["layout"] = opt.get("layout") or "split"
        await self._render_all()
