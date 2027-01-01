"""XeWay Textual TUI: main application shell, command palette, actions, and entry point run(X)."""
from __future__ import annotations

from functools import partial
import os
from pathlib import Path
import sys

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.command import DiscoveryHit, Hit, Hits, Provider
from textual.containers import Horizontal, Vertical
from textual.widgets import Button, ContentSwitcher, Footer, Input, ListItem, ListView, Static

from . import model as M
from .screens.bench import BenchPane
from .screens.installed import InstalledPane
from .screens.logs import LogsPane
from .screens.models import CatalogPane
from .screens.presets import PresetsPane
from .screens.running import DashboardPane
from .screens.wizard import WizardScreen
from .theme import Glyphs, color_wanted, make_textual_theme, sym, utf8_wanted
from .widgets.dialogs import ConfirmModal, HelpModal, InputModal
from .widgets.header import JobBanner, TopBar

SECTIONS: list[tuple[str, str]] = [
    ("running", "Dashboard"),
    ("installed", "Installed"),
    ("models", "Catalog"),
    ("presets", "Presets"),
    ("bench", "Bench"),
    ("log", "Logs"),
]
SECTION_KEYS = [k for k, _ in SECTIONS]


class XeWayCommands(Provider):
    """Command Palette provider: jump to sections, actions, installed models, and presets."""

    def _entries(self) -> list[tuple[str, str, object]]:
        app: XeWayApp = self.app  # type: ignore[assignment]
        items: list[tuple[str, str, object]] = [
            ("New Setup Wizard", "Install or configure a model", app.open_wizard),
            ("Toggle Router On/Off", "Single address for all running models", app.ask_router),
            ("Check Hub for Model Updates", "Compare installed files with Hugging Face", app.check_hub_updates),
            ("Check XeWay Updates", "Check GitHub Releases for a newer XeWay", app.ask_self_update),
            ("Show Keyboard Help", "Open keyboard and mouse reference", app.action_show_help),
        ]
        for i, (key, title) in enumerate(SECTIONS, start=1):
            items.append((f"Go to {i} {title}", f"Open the {title} section", partial(app.switch_section, key)))
        for gr in app.installed_groups():
            m = gr["base"]
            if m.get("error"):
                continue
            lbl = app.label_of(m)[0]
            items.append((f"Start: {lbl}", f"Start installed model {m['id']}", partial(app.ask_start_model, m)))
            items.append((f"Settings: {lbl}", f"Configure {m['id']} in Setup wizard", partial(app.open_wizard, model=m)))
        for p in app.live_view.get("presets") or []:
            if p.get("error"):
                continue
            m = app.model_by_id(p.get("model"))
            if m is not None:
                items.append((f"Preset: {p['name']}", f"Start preset {p['name']}", partial(app.ask_start_preset, p, m)))
        return items

    async def discover(self) -> Hits:
        for title, help_text, cb in self._entries()[:10]:
            yield DiscoveryHit(title, cb, help=help_text)

    async def search(self, query: str) -> Hits:
        matcher = self.matcher(query)
        for title, help_text, cb in self._entries():
            score = matcher.match(title)
            if score > 0:
                yield Hit(score, matcher.highlight(title), cb, help=help_text)


class XeWayApp(App[int]):
    """XeWay Textual Terminal User Interface."""

    TITLE = "XeWay"
    CSS_PATH = "styles.tcss"
    COMMANDS = App.COMMANDS | {XeWayCommands}

    BINDINGS = [
        Binding("1", "nav('running')", "Dashboard", show=False),
        Binding("2", "nav('installed')", "Installed", show=False),
        Binding("3", "nav('models')", "Catalog", show=False),
        Binding("4", "nav('presets')", "Presets", show=False),
        Binding("5", "nav('bench')", "Bench", show=False),
        Binding("6", "nav('log')", "Logs", show=False),
        Binding("n", "new_setup", "New Setup"),
        Binding("U", "self_update", "Update XeWay"),
        Binding("question_mark", "show_help", "Help"),
        Binding("q", "request_quit", "Quit"),
        Binding("ctrl+c", "request_quit", "Quit", show=False, priority=True),
    ]

    def __init__(
        self,
        X,
        glyphs: Glyphs | None = None,
        live: M.Live | None = None,
        catalog: M.Catalog | None = None,
        jobs: M.Jobs | None = None,
        start_live: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.X = X
        self.g = glyphs or Glyphs(True)
        self.version = getattr(X, "__version__", "")
        self.live = live or M.Live(X)
        self.cat = catalog or M.Catalog(X)
        self.jobs = jobs or M.Jobs()
        self._start_live = start_live
        self.section = "running"
        self.live_view = self.live.view()
        self._fit_cache: dict = {}
        self._log_cache: dict = {}
        self._cards_cache = None
        self._groups_of = None
        self._groups: list = []
        self._last_toast_at: float = 0.0
        self._suppress_nav = False
        self._last_nav_counts = None

    # ------------------------------------------------------------------ Compose & Lifecycle
    def compose(self) -> ComposeResult:
        yield TopBar(self.version, self.g, id="topbar")
        yield JobBanner(id="job-banner")
        with Horizontal(id="shell"):
            with Vertical(id="nav-rail"):
                yield Static("XEWAY", id="nav-title")
                yield ListView(
                    *[
                        ListItem(
                            Static(f"{'▸ ' if key == self.section else '  '}{i} {title}", id=f"nav-lbl-{key}"),
                            id=f"nav-{key}",
                            classes="active-section" if key == self.section else "",
                        )
                        for i, (key, title) in enumerate(SECTIONS, start=1)
                    ],
                    initial_index=0,
                    id="nav-list",
                )
                yield Button("+ New Setup (n)", id="nav-new-btn", variant="primary", compact=True)
                yield Static("", id="nav-spacer")
                yield Static("", id="nav-host")
            with ContentSwitcher(initial="running", id="main-area"):
                yield DashboardPane(id="running")
                yield InstalledPane(id="installed")
                yield CatalogPane(id="models")
                yield PresetsPane(id="presets")
                yield BenchPane(id="bench")
                yield LogsPane(id="log")
        yield Footer()

    def on_mount(self) -> None:
        self.register_theme(make_textual_theme())
        if color_wanted():
            self.theme = "xeway"
        if self._start_live:
            self.live.start()
        self._update_nav_counts(force=True)
        self._apply_responsive_layout()
        self._tick_ui()
        self.query_one("#running", DashboardPane).focus_primary()
        self._ui_timer = self.set_interval(0.3, self._tick_ui)

    def on_unmount(self) -> None:
        timer = getattr(self, "_ui_timer", None)
        if timer is not None:
            timer.stop()
        self.live.stop_ev.set()

    def _base_screen(self):
        return self.screen_stack[0] if self.screen_stack else None

    def on_resize(self) -> None:
        self._apply_responsive_layout()

    def _apply_responsive_layout(self) -> None:
        base = self._base_screen()
        if base is None:
            return
        w = self.size.width or 100
        try:
            rail = base.query_one("#nav-rail", Vertical)
            host_w = base.query_one("#nav-host", Static)
        except Exception:
            return
        if w < 100:
            rail.add_class("compact")
        else:
            rail.remove_class("compact")
        host_w.display = (self.size.height or 24) >= 24

    def _tick_ui(self) -> None:
        if not self.is_running:
            return
        self.live_view = self.live.view()
        self.jobs.finish()
        self._drain_toast()
        if self._base_screen() is None:
            return
        self._refresh_chrome()
        self._refresh_active_pane()

    def _drain_toast(self) -> None:
        msg, style, at = self.jobs.toast
        if msg and at > self._last_toast_at:
            self._last_toast_at = at
            sev = "error" if style == "bad" else "warning" if style == "warn" else "information"
            timeout = 10 if style == "bad" else 7 if style == "warn" else 5
            self.notify(msg, severity=sev, timeout=timeout)

    def _refresh_chrome(self) -> None:
        base = self._base_screen()
        if base is None:
            return
        try:
            crumb = self.current_crumb()
            base.query_one("#topbar", TopBar).refresh_status(crumb, self.live_view, self.size.width or 80)
            label, prog, started = self.jobs.state()
            base.query_one("#job-banner", JobBanner).refresh_job(label, prog, started)
            self._update_nav_counts()
            hw = self.host_words()
            base.query_one("#nav-host", Static).update("\n".join(hw) if hw else "")
        except Exception:
            return

    def _update_nav_counts(self, force: bool = False) -> None:
        base = self._base_screen()
        if base is None:
            return
        lv = self.live_view
        counts = {
            "running": len(lv.get("snaps") or []),
            "installed": len([gr for gr in self.installed_groups() if not gr["base"].get("error")]),
            "presets": len(lv.get("presets") or []),
        }
        sig = (self.section, tuple(sorted(counts.items())))
        if not force and sig == self._last_nav_counts:
            return
        self._last_nav_counts = sig
        try:
            for i, (key, title) in enumerate(SECTIONS, start=1):
                n = counts.get(key)
                cnt = f"  [dim]{n}[/]" if n else ""
                prefix = f"{self.g.cur} " if key == self.section else "  "
                base.query_one(f"#nav-lbl-{key}", Static).update(f"{prefix}{i} {title}{cnt}")
                item = base.query_one(f"#nav-{key}", ListItem)
                if key == self.section:
                    item.add_class("active-section")
                else:
                    item.remove_class("active-section")
        except Exception:
            return

    def _refresh_active_pane(self) -> None:
        base = self._base_screen()
        if base is None:
            return
        try:
            pane = base.query_one(f"#{self.section}")
        except Exception:
            return
        if hasattr(pane, "refresh_view"):
            pane.refresh_view()

    # ------------------------------------------------------------------ Navigation
    def current_crumb(self) -> str:
        if self.section == "models":
            base = self._base_screen()
            if base is not None:
                return base.query_one("#models", CatalogPane).current_crumb()
        return dict(SECTIONS).get(self.section, "")

    def switch_section(self, key: str, focus_content: bool = True) -> None:
        if key not in SECTION_KEYS:
            return
        base = self._base_screen()
        if base is None:
            return
        self.section = key
        base.query_one("#main-area", ContentSwitcher).current = key
        self._suppress_nav = True
        try:
            base.query_one("#nav-list", ListView).index = SECTION_KEYS.index(key)
        finally:
            self._suppress_nav = False
        self._update_nav_counts(force=True)
        self._refresh_chrome()
        self._refresh_active_pane()
        if focus_content and len(self.screen_stack) == 1:
            pane = base.query_one(f"#{key}")
            if hasattr(pane, "focus_primary"):
                pane.focus_primary()

    def focus_nav(self) -> None:
        self.query_one("#nav-list", ListView).focus()

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        if self._suppress_nav or event.list_view.id != "nav-list":
            return
        iid = event.item.id or ""
        if iid.startswith("nav-"):
            self.switch_section(iid[4:], focus_content=True)

    def on_list_view_highlighted(self, event: ListView.Highlighted) -> None:
        if self._suppress_nav or event.list_view.id != "nav-list" or event.item is None:
            return
        iid = event.item.id or ""
        if iid.startswith("nav-"):
            key = iid[4:]
            if key in SECTION_KEYS and key != self.section:
                self.switch_section(key, focus_content=False)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "nav-new-btn":
            self.open_wizard()

    def action_nav(self, key: str) -> None:
        if isinstance(self.focused, Input):
            return
        self.switch_section(key, focus_content=True)

    def action_new_setup(self) -> None:
        if isinstance(self.focused, Input):
            return
        self.open_wizard()

    def action_self_update(self) -> None:
        if isinstance(self.focused, Input):
            return
        self.ask_self_update()

    def action_show_help(self) -> None:
        if isinstance(self.focused, Input):
            return
        self.push_screen(HelpModal(self.version, self.g))

    def action_request_quit(self) -> None:
        label, _p, _s = self.jobs.state()
        if label:
            self.open_confirm(
                "Quit while a job runs?",
                [
                    f"'{label}' is still running and will stop with XeWay.",
                    "A download resumes when started again. Running servers stay up either way.",
                ],
                [("quit", "Quit", "bad")],
                lambda choice: self.exit(0) if choice == "quit" else None,
            )
        else:
            self.exit(0)

    # ------------------------------------------------------------------ Derived Data Helpers
    def cards(self) -> list[tuple[str, str]]:
        """(PCI address, name) of every Intel card, in xeN order."""
        if self._cards_cache is None:
            try:
                pcis = [p for p, _sys in self.X._intel_cards()]
            except Exception:
                pcis = []
            names = {c.get("pci"): c.get("name") for c in self.live_view.get("cards") or []}
            out = [(p, names.get(p) or "Intel card") for p in pcis]
            if not names:
                return out
            self._cards_cache = out
        return self._cards_cache

    def host(self) -> dict:
        return self.X.host_memory(self.live_view.get("cards") or None)

    def host_words(self) -> list[str]:
        cards = self.live_view.get("cards") or []
        if not cards:
            return []
        names = {c.get("name", "card") for c in cards}
        h = self.host()
        return [
            f"{len(cards)}× {'/'.join(sorted(names))}"[:20],
            *([f"{h['vram'] / 2 ** 30:.0f} GiB VRAM"] if h.get("vram") else []),
            f"{h['ram'] / 2 ** 30:.0f} GiB RAM",
        ]

    def ram(self):
        for sn in self.live_view.get("snaps") or []:
            st = sn["st"] if isinstance(sn["st"], dict) else {}
            r = (st.get("machine") or {}).get("ram") or {}
            if r.get("total_gib"):
                return r.get("used_gib", 0), r["total_gib"]
        try:
            mi = {}
            with open("/proc/meminfo") as fh:
                for line in fh:
                    k, v = line.split(":", 1)
                    mi[k] = int(v.split()[0]) * 1024
            return (mi["MemTotal"] - mi["MemAvailable"]) / 2 ** 30, mi["MemTotal"] / 2 ** 30
        except (OSError, KeyError, ValueError):
            return None

    def fit_of(self, e: dict, t: dict) -> dict:
        h = self.host()
        k = (e["family"], t["label"], h.get("cards"), h.get("vram_use"), h.get("ram_use"))
        if k not in self._fit_cache:
            self._fit_cache[k] = M.quant_fit(self.X, e, t, h)
        return self._fit_cache[k]

    def installed_by_group(self) -> dict:
        out: dict = {}
        for m in self.live_view.get("models") or []:
            if m.get("error"):
                continue
            fam = self.X.family_of(m)
            if fam:
                out[fam.get("group")] = out.get(fam.get("group"), 0) + 1
        return out

    def installed_groups(self) -> list[dict]:
        ms = self.live_view.get("models") or []
        if self._groups_of is not ms:
            self._groups_of, self._groups = ms, self.X.model_groups(ms)
        return self._groups

    def model_by_id(self, mid):
        return next((m for m in self.live_view.get("models") or [] if m["id"] == mid and not m.get("error")), None)

    def label_of(self, m, fallback: str = "") -> tuple[str, str]:
        label, tag = self.X.model_label(m, fallback)
        return label.replace(" · ", f" {self.g.dot} "), tag

    def name_of(self, mid) -> str:
        return self.X.model_label(self.model_by_id(mid), mid)[0]

    def log_sources(self) -> list[tuple[str, Path | None]]:
        out: list[tuple[str, Path | None]] = [("Activity", None)]
        try:
            out += [(n, Path(p)) for n, p in self.X.logs()]
        except Exception:
            pass
        return out

    def log_lines(self, src: tuple[str, Path | None]) -> list[str]:
        _name, path = src
        if path is None:
            return [f"{t}  {m}" for t, m in list(self.jobs.log)]
        try:
            st = path.stat()
        except OSError:
            return [f"! {path} cannot be read"]
        k = (str(path), st.st_size, st.st_mtime)
        if self._log_cache.get("k") != k:
            self._log_cache = {"k": k, "lines": self.X.log_tail(2000, path)}
        return self._log_cache["lines"]

    def bench_mod(self):
        here = str(getattr(self.X, "HERE", ""))
        if here and here not in sys.path:
            sys.path.insert(0, here)
        import xeway_bench
        return xeway_bench

    def open_server_log(self, server_id: str) -> None:
        self.switch_section("log", focus_content=True)
        self.query_one("#log", LogsPane).select_source(server_id)

    # ------------------------------------------------------------------ Modals & Jobs
    def open_confirm(self, title: str, lines: list[str], buttons: list[tuple[str, str, str]], on_done) -> None:
        self.push_screen(ConfirmModal(title, lines, buttons), on_done)

    def open_input(self, title: str, prompt: str, default: str, fn, done_msg: str, most: int = 48) -> None:
        def _validate(val: str) -> str | None:
            try:
                fn(val)
            except (ValueError, OSError) as ex:
                return str(ex)
            return None

        def _after(val: str | None) -> None:
            if val is None:
                return
            self.jobs.note(done_msg.format(val), "ok")
            self.live._slow = 0
            self.live.kick.set()

        self.push_screen(InputModal(title, prompt, default=default, max_length=most, validator=_validate), _after)

    def run_job(self, label: str, fn, then=None) -> bool:
        if self.jobs.run(label, fn, then):
            return True
        self.jobs.say(f"! not now: {self.jobs.state()[0] or 'another job'} is still going")
        return False

    def files_changed(self) -> None:
        for fam in list(self.cat.sizes):
            e = next((v for gk, _t, _n in self.cat.groups() for v in self.cat.models(gk) if v["family"] == fam), None)
            if e is not None:
                self.cat.quants(e, reload=True)
        self._fit_cache.clear()
        self.live._slow = 0
        self.live.kick.set()

    def do_quick(self, fn, msg: str) -> None:
        try:
            fn()
            self.jobs.note(msg, "ok")
        except (ValueError, OSError) as ex:
            self.jobs.say(f"! {ex}")
        self.live._slow = 0
        self.live.kick.set()

    # ------------------------------------------------------------------ Actions
    def ask_stop_server(self, sv: dict) -> None:
        self.open_confirm(
            f"Stop {self.name_of(sv['id'])}?",
            [f"Clients on port {sv['port']} will disconnect until it starts again.", "Other servers keep running."],
            [("stop", "Stop it", "bad")],
            lambda ch: self.do_stop(sv) if ch == "stop" else None,
        )

    def ask_restart_server(self, sv: dict) -> None:
        m = self.model_by_id(sv["id"])
        if m is None:
            self.jobs.say(f"! {self.name_of(sv['id'])} is not an XeWay config: restart it where it was started")
            return
        self.open_confirm(
            f"Restart {self.name_of(sv['id'])}?",
            ["Stops and reloads with its current config."],
            [("go", "Restart", "warn")],
            lambda ch: self.do_start(m, [sv["pid"]]) if ch == "go" else None,
        )

    def ask_start_model(self, m: dict) -> None:
        try:
            plan = self.X.start_plan(m)
        except Exception as ex:
            self.jobs.say(f"! {ex}")
            return
        if plan.get("error"):
            self.jobs.say(f"! not started: {plan['error']}")
            return
        lines = [self.X.plan_words(plan)]
        stop_pids = [sv["pid"] for sv in plan["stop"]]
        btn_label = "Stop them and start" if stop_pids else "Start"
        btn_style = "warn" if stop_pids else "ok"
        self.open_confirm(
            f"Start {self.name_of(m['id'])}?",
            lines,
            [("go", btn_label, btn_style)],
            lambda ch: self.do_start(m, stop_pids) if ch == "go" else None,
        )

    def ask_start_preset(self, p: dict, m: dict) -> None:
        X = self.X
        try:
            plan = X.start_plan(X.previewed(m, p))
        except (ValueError, OSError) as ex:
            self.jobs.say(f"! preset {p['name']}: {ex}")
            return
        if plan.get("error"):
            self.jobs.say(f"! preset {p['name']}: {plan['error']}")
            return
        allow = [sv["pid"] for sv in plan["stop"]]

        def job(say, progress):
            X.apply_settings(m, p, say=say, progress=progress)
            progress(f"starting {self.name_of(m['id'])} (loading takes a few minutes)")
            return self._run_start(m, allow, say)

        self.open_confirm(
            f"Start preset {p['name']}?",
            [X.preset_line(p), X.plan_words(plan)],
            [("go", "Stop them and start" if allow else "Start", "warn" if allow else "ok")],
            lambda ch: self.run_job(f"starting preset {p['name']}", job, self._after_start(m)) if ch == "go" else None,
        )

    def ask_delete_preset(self, p: dict) -> None:
        self.open_confirm(
            f"Delete preset {p['name']}?",
            [f"presets/{p['name']}.json will be removed. The model and its config stay."],
            [("del", "Delete", "bad")],
            lambda ch: self.do_quick(lambda: self.X.delete_preset(p["name"]), f"preset {p['name']} deleted")
            if ch == "del" else None,
        )

    def ask_save_preset(self, m: dict) -> None:
        label = self.X.model_label(m)[0]
        self.open_input(
            "Save as a preset",
            f"Name for {label}'s current settings:",
            m["id"].replace("xeway-", "")[:48],
            lambda name: self.X.save_preset(name, self.X.preset_of(m)) and None,
            "preset {} saved",
        )

    def ask_router(self) -> None:
        X, rs = self.X, self.X.router_settings()
        port = rs["port"]
        if rs["on"]:
            self.open_confirm(
                f"Turn off router on port {port}?",
                [f"Clients on port {port} lose every model behind it. Servers moved behind it keep their own port until restart."],
                [("off", "Turn it off", "warn")],
                lambda ch: self.do_quick(
                    lambda: (X.save_router(on=False), X.stop_router(say=lambda _m: None)),
                    "router off",
                ) if ch == "off" else None,
            )
            return
        held = next((sn["running"] for sn in self.live_view.get("snaps") or [] if sn["running"]["port"] == port), None)
        lines = [
            f"Every running model answers on port {port}; requests route by their \"model\" field, "
            "and the web console gets a model picker.",
        ]
        if held:
            lines.append(
                f"{self.name_of(held['id'])} listens on port {port} now: the router starts once it restarts "
                f"behind it (r), on port {port + X.ROUTER_SHIFT}."
            )
        self.open_confirm(
            f"Serve every model on port {port}?",
            lines,
            [("on", "Turn it on", "ok")],
            lambda ch: self.do_quick(
                lambda: (X.save_router(on=True), X.ensure_router(say=self.jobs.say)),
                "router on",
            ) if ch == "on" else None,
        )

    def check_hub_updates(self) -> None:
        if not hasattr(self.X, "check_updates"):
            self.notify("Hub update check is not available in this backend", severity="warning")
            return

        def checked(rows):
            if rows is None:
                return
            words, well = self.X.updates_words(rows, self.name_of)
            self.jobs.note("the Hub: " + words, "ok" if well else "warn")
            self.live._slow = 0
            self.live.kick.set()

        self.run_job(
            "checking the Hub for newer model files",
            lambda say, _progress: self.X.check_updates(say=say),
            checked,
        )

    def ask_update_model(self, m: dict, gr: dict, sv: dict | None) -> None:
        X = self.X
        if not hasattr(X, "update_size"):
            return
        label = X.model_label(m)[0]
        try:
            u = next((found for i in sorted(gr["ids"] | {m["id"]}) if (found := X.update_of(i))), None)
            if u is not None:
                err = M.update_row_error(X, u)
                if err:
                    raise ValueError(err)
                words = X.update_words(u)
                gb = sum(c.get("size") or 0 for c in u["changed"]) / 1e9
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as ex:
            self.jobs.say(f"! {label}: cannot read update record {X.UPDATES_FILE} ({ex}); update state is unknown")
            return
        if u is None:
            self.jobs.say(f"{label}: no update known - press c to check the Hub")
            return
        if sv is not None:
            self.jobs.say(f"! {label} is running: stop it first (s), then press u")
            return

        def job(say, progress):
            try:
                et = X.size_of_config(m)
            except (OSError, ValueError) as ex:
                return ("err", f"{label}: could not inspect installed local state ({ex})")
            if et is None:
                return ("err", f"{label}: the Hub did not answer")
            try:
                ok = X.update_size(*et, say=say, progress=progress)
            except ValueError as ex:
                return ("err", str(ex))
            return ("ok", ok)

        def then(res):
            self.files_changed()
            if res and res[0] == "err":
                self.jobs.say("! " + res[1])
            elif res:
                self.jobs.note(
                    f"{label} updated - start it again to use the new files"
                    if res[1] else f"{label}: the update did not finish (see Logs)",
                    "ok" if res[1] else "warn",
                )

        self.open_confirm(
            f"Update {label}?",
            [
                words,
                f"Downloads about {gb:.0f} GB, then rebuilds its pack (and tensor halves).",
                "Old files are moved aside, not deleted; conversation saves too.",
            ],
            [("go", "Update", "warn")],
            lambda ch: self.run_job(f"updating {label}", job, then) if ch == "go" else None,
        )

    def ask_install_quant(self, e: dict, t: dict) -> None:
        X = self.X
        if t.get("config"):
            self.jobs.note(f"{t['label']} is installed already (configs/{t['config']}.json): Enter configures it", "text")
            return
        free_error = ""
        try:
            free = X.disk_free(Path(t["dir"])) / 1e9
        except (OSError, ValueError) as ex:
            free = None
            free_error = str(ex)
        ft = self.fit_of(e, t)
        gtitle = next((g[1] for g in self.cat.groups() if g[0] == e.get("group")), "")
        author = M.model_name(e, gtitle)
        title = f"{gtitle} ({author}) {t['label']}" if gtitle else f"{author} {t['label']}"
        free_words = f"{free:.0f} GB free" if free is not None else f"free space unknown ({free_error})"

        if e.get("local"):
            if not t.get("installed") and not t.get("planned") and e.get("native_pack"):
                cfg = X.native_tier_config(e, t.get("tier") or e.get("tier")) if hasattr(X, "native_tier_config") else {}
                repo = t.get("prebuilt_repo") or cfg.get("prebuilt_repo")
                if repo:
                    size = int(t.get("download") or cfg.get("pack_bytes") or X.native_pack_estimate(e)[1])
                    lines = [
                        f"Downloads staged native pack {size / 1e9:.1f} GB from huggingface.co/{repo} into {t['dir']}.",
                        f"{free_words}; needs about {size / 1e9 + 4:.0f} GB.",
                        f"{sym(self.g, ft['sym'])} {ft['words']}.",
                        f"License: {e.get('license') or 'see source repository'}.",
                    ]
                    button = "Download pack"
                else:
                    ck, pk = X.native_pack_estimate(e)
                    lines = [
                        f"Downloads huggingface.co/{e['native_pack']['repo']} ({ck / 1e9:.0f} GB) and builds "
                        f"the native pack ({pk / 1e9:.0f} GB) into {t['dir']}.",
                        f"{free_words}; needs about {(ck + pk) / 1e9 + 4:.0f} GB.",
                        f"{sym(self.g, ft['sym'])} {ft['words']}.",
                        f"License: {e.get('license') or 'see source repository'}.",
                    ]
                    button = "Download and pack"
            else:
                lines = [
                    f"Local artifact at {t['dir']} ({free_words}).",
                    f"{sym(self.g, ft['sym'])} {ft['words']}.",
                    f"License: {e.get('license') or 'see source repository'}.",
                ]
                if not t.get("installed"):
                    lines.insert(0, "Local files are missing: " + ", ".join(t.get("local_missing") or []))
                button = "Set up" if t.get("installed") else "Check again"
        else:
            repo = e.get("repo") or e.get("source")
            where = f"huggingface.co/{repo}" if repo else "local storage"
            lines = [
                f"{t['download'] / 1e9:.1f} GB from {where} ({free_words}).",
                f"{sym(self.g, ft['sym'])} {ft['words']}.",
                f"License: {e.get('license') or 'see repository'}.",
            ]
            button = "Download and install"

        def then(mid):
            self.files_changed()
            if mid:
                self.jobs.note(f"{t['label']} installed as configs/{mid}.json", "ok")
            else:
                self.jobs.say(f"! {t['label']} was not installed: see Logs (installing again resumes)")

        self.open_confirm(
            f"Install {title}?",
            lines,
            [("go", button, "ok")],
            lambda ch: self.run_job(f"installing {t['label']}", lambda say, prog: X.fetch(e, t, say=say, progress=prog), then)
            if ch == "go" else None,
        )

    def ask_remove_model(self, m: dict, layouts=()) -> None:
        X = self.X
        group = [m, *layouts]
        ids = {x["id"] for x in group}
        label = m["id"] if m.get("error") else X.model_label(m)[0]
        if any(sn["running"]["id"] in ids for sn in self.live_view.get("snaps") or []):
            self.jobs.say(f"! {label} is running: stop it first (s)")
            return
        try:
            plan = X.removal_plan(m, ids - {m["id"]}) if not m.get("error") else {
                "bytes": 0, "presets": [], "files": [], "kept": []
            }
            presets = list(plan["presets"])
            for x in layouts:
                presets += X.removal_plan(x)["presets"]
        except Exception as ex:
            self.jobs.say(f"! {ex}")
            return

        n = len(group)
        lines = [f"Its config{'s' if n > 1 else ''} ({n}) will be removed (a backup copy is kept)."]
        if presets:
            lines.append(f"Presets using it are removed too: {', '.join(presets)}.")
        if plan["files"]:
            lines.append(
                f"With files: {len(plan['files'])} folder(s), {plan['bytes'] / 1e9:.1f} GB, unused by other configs."
            )
        if plan.get("kept"):
            lines.append(f"Kept (used by other configs): {len(plan['kept'])} folder(s).")
        buttons = [("cfg", "Remove config" + ("s" if n > 1 else ""), "warn")]
        if plan["files"]:
            buttons.append(("all", f"Remove + files ({plan['bytes'] / 1e9:.0f} GB)", "bad"))

        def go(which: str | None):
            if which not in ("cfg", "all"):
                return

            def job(say, _progress):
                for x in layouts:
                    if not X.remove_model(x, False, say=say):
                        return False
                return X.remove_model(m, which == "all", say=say, besides=frozenset(ids - {m["id"]}))

            def then(ok):
                self.files_changed()
                self.jobs.note(f"{label} removed", "ok") if ok else self.jobs.say(f"! {label} was not removed")

            self.run_job(f"removing {label}", job, then)

        self.open_confirm(f"Remove {label}?", lines, buttons, go)

    def ask_self_update(self) -> None:
        X = self.X
        if not hasattr(X, "check_self_update"):
            return

        def job(_say, progress):
            progress("checking github.com/WelcomeToTheWeb/XeWay releases")
            try:
                return ("info", X.check_self_update(refresh=True))
            except Exception as ex:
                return ("err", f"update check failed: {ex}")

        def checked(res):
            if not res:
                return
            if res[0] == "err":
                self.jobs.say("! " + res[1])
                return
            info = res[1]
            if not info["update"]:
                self.jobs.note(f"XeWay {info['current']} is up to date (latest {info['tag'] or '?'})", "ok")
                return
            if info.get("source_checkout"):
                self.jobs.note(
                    f"update available {info['tag']} ({info.get('url')}); source checkout: git pull && ./install.sh",
                    "warn",
                )
                return
            lines = [f"XeWay {info['current']} -> {info['latest']}"] + (info.get("body") or "").strip().splitlines()[:6]
            if info.get("system_install"):
                lines.append("System install (/opt/xeway): downloads verified package; install with your package manager.")
            else:
                lines.append(f"Downloads verified release installer and upgrades {X.HERE}; configs, presets, and models stay.")
                if self.live_view.get("snaps"):
                    lines.append("Running models keep the old release until restarted.")

            def go(ch):
                if ch != "go":
                    return

                def then(out):
                    ok = bool(out and out[0])
                    self.jobs.note(
                        ("updated: " if ok else "! ") + (out[1] if out else "update did not finish"),
                        "ok" if ok else "warn",
                    )

                self.run_job(
                    f"updating XeWay to {info['latest']}",
                    lambda say, progress: X.run_self_update(info, say=say, progress=progress, assume_yes=True),
                    then,
                )

            self.open_confirm(f"Update XeWay to {info['tag']}?", lines, [("go", "Update XeWay", "warn")], go)

        self.run_job("checking for XeWay updates", job, checked)

    def _run_start(self, m: dict, allow: list, say) -> tuple[bool, str]:
        """Run X.start() while capturing its final failure reason so toasts do not clobber it."""
        msgs: list[str] = []

        def capture(msg) -> None:
            s = str(msg).strip()
            if s:
                msgs.append(s)
            say(msg)

        ok = bool(self.X.start(m, allow, say=capture))
        if ok:
            return True, ""
        errs = [s.lstrip("! ").strip() for s in msgs if s.startswith("!")]
        non_prog = [s.lstrip("! ").strip() for s in msgs if not s.lower().startswith("starting ")]
        why = errs[-1] if errs else (non_prog[-1] if non_prog else (msgs[-1] if msgs else ""))
        return False, why

    def _after_start(self, m: dict):
        def then(res):
            self.live.kick.set()
            if isinstance(res, tuple):
                ok, why = res
            else:
                ok, why = res, ""
            if ok:
                self.jobs.note(f"running: {self.name_of(m['id'])}", "ok")
                self.switch_section("running", focus_content=True)
            elif ok is not None:
                if why:
                    self.jobs.say(f"! {self.name_of(m['id'])} did not start: {why}")
                else:
                    self.jobs.say(f"! did not start, see Logs (6): {self.name_of(m['id'])}")
        return then

    def do_start(self, m: dict, allow: list) -> None:
        self.run_job(
            f"starting {self.name_of(m['id'])}",
            lambda say, _prog: self._run_start(m, allow, say),
            self._after_start(m),
        )

    def do_stop(self, sv: dict) -> None:
        def then(ok):
            self.live.kick.set()
            name = self.name_of(sv["id"])
            self.jobs.note(f"stopped: {name}", "ok") if ok else self.jobs.say(f"! did not stop: {name}")

        self.run_job(f"stopping {self.name_of(sv['id'])}", lambda say, _prog: self.X.stop(sv, say=say), then)

    # ------------------------------------------------------------------ Unified Setup Wizard
    def open_wizard(self, model=None, preset=None, e=None, t=None) -> None:
        try:
            wz = M.Wizard(self.X, self.cat, self.host(), self.cards(), self.live_view.get("snaps") or [], model, preset)
        except Exception as ex:
            self.jobs.say(f"! setup cannot open: {type(ex).__name__}: {ex}")
            return
        if e is not None:
            groups = [gk for gk, _t, _n in self.cat.groups()]
            wz.gi = groups.index(e["group"]) if e.get("group") in groups else 0
            wz.vi = next((i for i, v in enumerate(self.cat.models(groups[wz.gi])) if v["family"] == e["family"]), 0)
            wz.e = e
            if t is not None:
                wz.step = M.STEPS.index("quant")
                wz.take_quant(t)
            else:
                wz.goto("quant")
        self.push_screen(WizardScreen(wz))

    def finish_wizard(self, screen: WizardScreen) -> None:
        wz = screen.wz
        X, f = self.X, wz.f
        allow = None
        if f["start"] and wz.m is not None:
            try:
                plan = X.start_plan(X.previewed(wz.m, wz.settings()))
            except (ValueError, OSError) as ex:
                screen._set_error(str(ex))
                return
            if plan.get("error"):
                screen._set_error(plan["error"])
                return
            if plan["stop"]:
                names = ", ".join(self.name_of(sv["id"]) for sv in plan["stop"])
                self.open_confirm(
                    "Stop servers to start it?",
                    [
                        f"Starting {self.name_of(wz.m['id'])} stops {names} first (they use its cards or port).",
                        X.plan_words(plan),
                    ],
                    [("go", "Stop them and go", "warn")],
                    lambda ch: self._run_wizard_finish(screen, [sv["pid"] for sv in plan["stop"]])
                    if ch == "go" else None,
                )
                return
            allow = []
        self._run_wizard_finish(screen, allow)

    def _run_wizard_finish(self, screen: WizardScreen, allow) -> None:
        wz = screen.wz
        X, f = self.X, wz.f
        e, t, m0 = wz.e, wz.t, wz.m
        settings, preset = wz.settings(), wz.settings(for_preset=True)
        name = f["name"] if f["save"] else None
        images, unc, had = f["images"], f["uncensored"], wz.had_images
        vram = f.get("img_vram") or "none"
        start = f["start"]

        def job(say, progress):
            last_msg = []

            def capture_say(msg):
                s = str(msg).strip()
                if s:
                    last_msg.append(s)
                say(msg)

            m = m0
            if m is None:
                mid = X.fetch(e, t, say=capture_say, progress=progress)
                if not mid:
                    why = last_msg[-1] if last_msg else "see Logs (starting again resumes download)"
                    return ("err", f"{t['label']} was not installed: {why}")
                m = next((x for x in X.models() if x["id"] == mid and not x.get("error")), None)
                if m is None:
                    return ("err", f"configs/{mid}.json was not written")
            progress("writing settings")
            try:
                X.apply_settings(m, {**settings, "model": m["id"]}, say=say, progress=progress)
            except (ValueError, OSError) as ex:
                return ("err", f"settings not saved: {ex}")
            if images and not had:
                if not X.images_on(m, images, unc, vram=vram, say=say, progress=progress):
                    return ("err", "image generation was not added: see Logs")
            elif not images and had:
                X.images_off(m)
            if images and hasattr(X, "images_vram"):
                if not had:
                    progress(f"image model VRAM: {vram}, for every config with image generation")
                    X.images_vram(vram, say=say, skip=m["id"])
                elif vram != X.image_vram_of(m["cfg"]):
                    progress(f"image model VRAM: {vram}, for every config with image generation")
                    X.images_vram(vram, say=say)
            if name:
                try:
                    X.save_preset(name, {**preset, "model": m["id"]})
                except (ValueError, OSError) as ex:
                    return ("err", f"preset not saved: {ex}")
            if not start:
                return ("done", m, None, "")
            plan = X.start_plan(m)
            if plan.get("error"):
                return ("err", f"set up, but not started: {plan['error']}")
            if plan["stop"] and (allow is None or any(sv["pid"] not in allow for sv in plan["stop"])):
                return ("confirm", m, plan)
            progress(f"starting {self.name_of(m['id'])} (loading takes a few minutes)")
            ok, why = self._run_start(m, [sv["pid"] for sv in plan["stop"]], say)
            return ("done", m, ok, why)

        def then(res):
            self.files_changed()
            if not res:
                return
            if res[0] == "err":
                if self.screen is screen:
                    screen._set_error(res[1])
                self.jobs.say("! " + res[1])
            elif res[0] == "confirm":
                _k, m, plan = res
                if self.screen is screen:
                    screen.dismiss(None)
                names = ", ".join(self.name_of(sv["id"]) for sv in plan["stop"])
                self.open_confirm(
                    f"Start {self.name_of(m['id'])}?",
                    [f"It is installed. Starting it stops {names} first.", X.plan_words(plan)],
                    [("go", "Stop them and start", "warn")],
                    lambda ch: self.do_start(m, [sv["pid"] for sv in plan["stop"]]) if ch == "go" else None,
                )
            else:
                _k, m, ok, why = res
                if self.screen is screen:
                    screen.dismiss(None)
                bits = (
                    [f"{self.name_of(m['id'])} set up"]
                    + ([f"preset {name} saved"] if name else [])
                )
                if start and not ok:
                    detail = f"did not start: {why}" if why else "did not start (see Logs)"
                    self.jobs.say("! " + ", ".join(bits + [detail]))
                else:
                    if start:
                        bits.append("started")
                    self.jobs.note(", ".join(bits), "ok")
                self.switch_section("running" if start and ok else "installed", focus_content=True)

        label = f"installing {t['label']}" if m0 is None else f"setting up {m0['id']}"
        if not self.jobs.run(label, job, then):
            screen._set_error("Another job is running.")
        else:
            screen._set_error("")
            self.jobs.note(f"{label}: follow progress in the banner or Logs", "text")


# Backwards-compatible alias
App = XeWayApp


def run(X) -> int:
    if not os.isatty(0) or not os.isatty(1):
        print("xeway: the TUI needs a terminal (try: xeway status)")
        return 2
    if os.environ.get("TERM", "") in ("", "dumb", "unknown"):
        print(
            f"xeway: this terminal (TERM={os.environ.get('TERM', '')!r}) cannot draw the TUI; "
            "xeway status and xeway help work anywhere"
        )
        return 2
    app = XeWayApp(X, Glyphs(utf8_wanted()))
    rc = app.run()
    label, _p, _s = app.jobs.state()
    if label:
        print(f"xeway: '{label}' was stopped with the TUI; starting it again resumes it")
    return 0 if rc is None else int(rc)
