"""Scrollable responsive XPU grid supporting 1..N Intel Arc GPUs + system RAM."""
from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Grid, Horizontal, VerticalScroll
from textual.widget import Widget
from textual.widgets import ProgressBar, Sparkline, Static

from ..theme import Glyphs


class XpuCard(Widget):
    """Live telemetry card for a single Intel Arc GPU (xeN)."""

    def __init__(self, card_key: str, glyphs: Glyphs, **kwargs):
        super().__init__(**kwargs)
        self.card_key = card_key
        self._g = glyphs
        self._pending: tuple | None = None

    def compose(self) -> ComposeResult:
        yield Static("", classes="xpu-head", id="head")
        with Horizontal(classes="xpu-metric-row"):
            yield Static("Load", classes="xpu-metric-label")
            yield ProgressBar(total=100, show_eta=False, show_percentage=False, classes="xpu-bar", id="load-bar")
            yield Static("", classes="xpu-val", id="load-val")
            yield Sparkline([], classes="xpu-spark", id="load-spark")
            yield Static("", classes="xpu-right", id="temp-val")
        with Horizontal(classes="xpu-metric-row"):
            yield Static("VRAM", classes="xpu-metric-label")
            yield ProgressBar(total=100, show_eta=False, show_percentage=False, classes="xpu-bar", id="vram-bar")
            yield Static("", classes="xpu-val", id="vram-val")
            yield Sparkline([], classes="xpu-spark", id="vram-spark")
            yield Static("", classes="xpu-right", id="freq-val")
        with Horizontal(classes="xpu-metric-row"):
            yield Static("Power", classes="xpu-metric-label")
            yield ProgressBar(total=100, show_eta=False, show_percentage=False, classes="xpu-bar", id="pwr-bar")
            yield Static("", classes="xpu-val", id="pwr-val")
            yield Sparkline([], classes="xpu-spark", id="pwr-spark")
            yield Static("", classes="xpu-right", id="eng-val")

    def on_mount(self) -> None:
        if self._pending is not None:
            args = self._pending
            self._pending = None
            self.update_card(*args)

    def update_card(self, c: dict, owners: list[str], busy_hist: list, mem_hist: list, pwr_hist: list) -> None:
        if not self.is_mounted:
            self._pending = (c, owners, busy_hist, mem_hist, pwr_hist)
            return
        g = self._g
        idx = c.get("idx", "?")
        name = c.get("name") or "Intel Arc GPU"
        pci = c.get("pci") or ""
        link = c.get("link_short") or ""
        link_col = "#ffaf00" if c.get("link_below") else "#8a8f9e"
        owner_txt = ", ".join(owners) if owners else "free"
        owner_col = "#00d787" if owners else "#8a8f9e"
        parts = [f"[bold #38a3ff]xe{idx}[/] [bold]{name}[/]"]
        if pci:
            parts.append(f"[#8a8f9e]{pci}[/]")
        if link:
            parts.append(f"[{link_col}]{link}[/]")
        parts.append(f"[{owner_col}]{owner_txt}[/]")
        self.query_one("#head", Static).update("  ".join(parts))

        busy = c.get("busy")
        self.query_one("#load-bar", ProgressBar).update(
            total=100, progress=max(0.0, min(100.0, float(busy))) if isinstance(busy, (int, float)) else 0.0
        )
        self.query_one("#load-val", Static).update(
            f"{busy:5.1f}%" if isinstance(busy, (int, float)) else "    ?"
        )
        b_vals = [float(v) for v in busy_hist if isinstance(v, (int, float))]
        self.query_one("#load-spark", Sparkline).data = b_vals if any(v > 0 for v in b_vals) else []
        t, mtp = c.get("temp"), c.get("mem_temp")
        hot = isinstance(t, (int, float)) and t >= 90
        t_txt = (f"{t:.0f}{g.deg}C" if isinstance(t, (int, float)) else "?") + (
            f" mem {mtp:.0f}{g.deg}C" if isinstance(mtp, (int, float)) else ""
        )
        self.query_one("#temp-val", Static).update(f"[#ffaf00]! {t_txt}[/]" if hot else f"[#8a8f9e]{t_txt}[/]")

        mt, mu = c.get("mem_total"), c.get("mem_used")
        vram_pct = (100.0 * mu / mt) if isinstance(mu, (int, float)) and isinstance(mt, (int, float)) and mt else 0.0
        self.query_one("#vram-bar", ProgressBar).update(total=100, progress=max(0.0, min(100.0, vram_pct)))
        self.query_one("#vram-val", Static).update(
            f"{mu / 2 ** 30:.1f}/{mt / 2 ** 30:.1f} GiB" if isinstance(mu, (int, float)) and mt else "?"
        )
        m_vals = [float(v) * 100.0 for v in mem_hist if isinstance(v, (int, float))]
        self.query_one("#vram-spark", Sparkline).data = m_vals if any(v > 0 for v in m_vals) else []
        f, fm = c.get("freq"), c.get("freq_max")
        freq_txt = (
            f"{f:.0f}/{fm:.0f} MHz" if isinstance(f, (int, float)) and isinstance(fm, (int, float))
            else f"{f:.0f} MHz" if isinstance(f, (int, float)) else ""
        )
        self.query_one("#freq-val", Static).update(f"[#8a8f9e]{freq_txt}[/]")

        p = c.get("power")
        lim = c.get("power_cap") or c.get("power_limit") or 275.0
        pwr_pct = (100.0 * p / lim) if isinstance(p, (int, float)) and lim else 0.0
        self.query_one("#pwr-bar", ProgressBar).update(total=100, progress=max(0.0, min(100.0, pwr_pct)))
        self.query_one("#pwr-val", Static).update(f"{p:5.0f} W" if isinstance(p, (int, float)) else "    ?")
        p_vals = [float(v) for v in pwr_hist if isinstance(v, (int, float))]
        self.query_one("#pwr-spark", Sparkline).data = p_vals if any(v > 0 for v in p_vals) else []
        eng = [f"{n} {c[n]:.0f}%" for n in ("compute", "copy", "media", "render") if isinstance(c.get(n), (int, float))]
        self.query_one("#eng-val", Static).update(f"[#8a8f9e]{'  '.join(eng[:2])}[/]")


class XpuGrid(VerticalScroll):
    """Scrollable Intel Arc GPU grid (1..8+ cards) + system RAM bar."""

    def __init__(self, glyphs: Glyphs, **kwargs):
        super().__init__(**kwargs)
        self._g = glyphs
        self._card_keys: list[str] = []
        self._card_widgets: list[XpuCard] = []

    def compose(self) -> ComposeResult:
        with Horizontal(id="xpu-ram-row"):
            yield Static("[bold #38a3ff]RAM[/]  ", id="ram-label")
            yield ProgressBar(total=100, show_eta=False, show_percentage=False, id="ram-bar")
            yield Static("", id="ram-val")
        yield Static("", id="xpu-empty")
        yield Grid(id="xpu-cards-wrap")

    def refresh_xpus(self, cards: list[dict], owners_by_pci: dict[str, list[str]], live, ram_info, width: int) -> None:
        ram_row = self.query_one("#xpu-ram-row", Horizontal)
        if ram_info:
            used, total = ram_info
            ram_row.display = True
            pct = (100.0 * used / total) if total else 0.0
            self.query_one("#ram-bar", ProgressBar).update(total=100, progress=max(0.0, min(100.0, pct)))
            self.query_one("#ram-val", Static).update(f"  {used:.0f} / {total:.0f} GiB")
        else:
            ram_row.display = False

        empty = self.query_one("#xpu-empty", Static)
        wrap = self.query_one("#xpu-cards-wrap", Grid)
        if not cards:
            empty.display = True
            empty.update(f"[#ffaf00]{self._g.warn} No Intel Arc GPU detected.[/]")
            if self._card_keys:
                wrap.remove_children()
                self._card_keys = []
                self._card_widgets = []
            return
        empty.display = False

        if width >= 116 and len(cards) >= 2:
            wrap.add_class("wide")
        else:
            wrap.remove_class("wide")

        keys = [str(c.get("pci") or f"idx-{c.get('idx', i)}") for i, c in enumerate(cards)]
        if keys != self._card_keys:
            wrap.remove_children()
            self._card_keys = keys
            self._card_widgets = []
            for key in keys:
                w = XpuCard(key, self._g)
                self._card_widgets.append(w)
                wrap.mount(w)

        for card_w, c in zip(self._card_widgets, cards):
            pci = c.get("pci", "?")
            card_w.update_card(
                c,
                owners_by_pci.get(pci, []),
                live.series("busy", pci),
                live.series("mem", pci),
                live.series("power", pci),
            )
