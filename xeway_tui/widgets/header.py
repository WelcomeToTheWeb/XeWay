"""Top status bar and collapsible active-job banner with live progress bar."""
from __future__ import annotations

import re
import time
from rich.markup import escape as esc
from textual.app import ComposeResult
from textual.widget import Widget
from textual.widgets import ProgressBar, Static

from ..model import fmt_dur
from ..theme import Glyphs

_PCT_RE = re.compile(r"(?<!\d)(\d{1,3}(?:\.\d+)?)\s*%")


def parse_progress_pct(text: str) -> float | None:
    """Extract a 0..100 percentage from a job progress string, or None when indeterminate."""
    if not text:
        return None
    m = _PCT_RE.search(text)
    if not m:
        return None
    try:
        return max(0.0, min(100.0, float(m.group(1))))
    except ValueError:
        return None


class TopBar(Widget):
    """Single-line header: brand pill, version, breadcrumb, server/router/GPU summary."""

    def __init__(self, version: str = "", glyphs: Glyphs | None = None, **kwargs):
        super().__init__(**kwargs)
        self._version = version
        self._g = glyphs or Glyphs(True)

    def compose(self) -> ComposeResult:
        yield Static(f" {self._g.chip}XeWay ", id="brand-badge")
        yield Static(self._version, id="version-label")
        yield Static("Dashboard", id="crumb-label")
        yield Static("", id="status-strip")

    def refresh_status(self, crumb: str, live_view: dict, avail_width: int = 80) -> None:
        g = self._g
        self.query_one("#crumb-label", Static).update(crumb)
        snaps = live_view.get("snaps") or []
        cards = live_view.get("cards") or []
        rt = live_view.get("router") or {}
        bits: list[str] = []
        if live_view.get("error"):
            err = str(live_view["error"])[:42]
            bits.append(f"[#ffaf00]{g.warn} {esc(err)}[/]")
        elif not live_view.get("loaded"):
            bits.append("[#8a8f9e]loading…[/]")
        else:
            ready = sum(1 for s in snaps if s.get("ready"))
            if snaps:
                col = "#00d787" if ready == len(snaps) else "#ffaf00"
                bits.append(f"[{col}]{g.on} {len(snaps)} running[/]")
            else:
                bits.append(f"[#8a8f9e]{g.off} idle[/]")
            if rt.get("on"):
                rcol = "#00d787" if rt.get("running") else "#ffaf00"
                bits.append(f"[{rcol}]router :{rt.get('port', '')}[/]")
            if cards:
                if avail_width >= 105 and len(cards) <= 4:
                    for c in cards:
                        t, p = c.get("temp"), c.get("power")
                        hot = isinstance(t, (int, float)) and t >= 90
                        col = "#ffaf00" if hot else "#8a8f9e"
                        if isinstance(t, (int, float)) and isinstance(p, (int, float)):
                            bits.append(f"[{col}]xe{c.get('idx', '?')} {t:.0f}{g.deg}C {p:.0f}W[/]")
                        else:
                            bits.append(f"[{col}]xe{c.get('idx', '?')}[/]")
                else:
                    temps = [c["temp"] for c in cards if isinstance(c.get("temp"), (int, float))]
                    powers = [c["power"] for c in cards if isinstance(c.get("power"), (int, float))]
                    hot = any(t >= 90 for t in temps)
                    col = "#ffaf00" if hot else "#8a8f9e"
                    parts = [f"{len(cards)} GPUs"]
                    if temps:
                        parts.append(f"max {max(temps):.0f}{g.deg}C")
                    if powers:
                        parts.append(f"{sum(powers):.0f}W")
                    bits.append(f"[{col}]{' '.join(parts)}[/]")
        self.query_one("#status-strip", Static).update("  ".join(bits))


class JobBanner(Widget):
    """Collapsible 1-row banner shown while a background job is active, with a determinate/pulsing ProgressBar."""

    SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

    def compose(self) -> ComposeResult:
        yield Static("", id="job-text")
        yield ProgressBar(total=None, show_eta=False, show_percentage=True, id="job-bar")
        yield Static("", id="job-elapsed")

    def refresh_job(self, label: str, progress: str, started: float) -> None:
        if not label:
            self.remove_class("active")
            return
        self.add_class("active")
        sp = self.SPINNER[int(time.time() * 8) % len(self.SPINNER)]
        prog = f"  [#8a8f9e]{esc(progress)}[/]" if progress else ""
        self.query_one("#job-text", Static).update(f"[bold #38a3ff]{sp}[/] {esc(label)}{prog}")
        pct = parse_progress_pct(progress)
        bar_w = self.query_one("#job-bar", ProgressBar)
        if pct is not None:
            bar_w.update(total=100, progress=pct)
        else:
            bar_w.update(total=None)
        self.query_one("#job-elapsed", Static).update(fmt_dur(time.time() - started))
