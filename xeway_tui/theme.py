"""XeWay TUI theme, glyphs, and status styling helpers.

Graphite dark surface with electric-blue accent (#0087ff) and chip indigo (#5f5fff).
Status indicators always pair colour with a symbol (✓ ~ ✗ !) so nothing relies on colour alone.
Importing this module does not require Textual at import time (non-TUI tests may import it).
"""
from __future__ import annotations

import locale
import os

STYLES = ("text", "mute", "accent", "head", "ok", "warn", "bad", "sel", "sel_dim", "key", "bar_bg", "brand")

# Rich markup colour map matching XeWay's Textual theme
RICH_COLORS = {
    "text": "#d6d8de",
    "mute": "#8a8f9e",
    "accent": "bold #0087ff",
    "head": "bold #38a3ff",
    "brand": "bold #5f5fff",
    "ok": "#00d787",
    "warn": "#ffaf00",
    "bad": "bold #ff5f5f",
    "key": "bold #38a3ff",
}


def color_wanted(env=os.environ) -> bool:
    return not env.get("NO_COLOR") and env.get("TERM", "") not in ("dumb", "") and not env.get("XEWAY_NO_COLOR")


def utf8_wanted(env=os.environ) -> bool:
    if env.get("XEWAY_ASCII") or env.get("TERM") == "dumb":
        return False
    enc = (locale.getpreferredencoding(False) or "").lower()
    return "utf" in enc or "utf" in (env.get("LANG", "") + env.get("LC_ALL", "")).lower()


class Glyphs:
    def __init__(self, utf8: bool = True):
        u = utf8
        self.ok = "✓" if u else "+"
        self.no = "✗" if u else "x"
        self.part = "~"
        self.warn = "!"
        self.on = "●" if u else "*"
        self.off = "○" if u else "o"
        self.cur = "▸" if u else ">"
        self.dot = "·" if u else "-"
        self.more = "…" if u else "~"
        self.right = "›" if u else ">"
        self.left = "‹" if u else "<"
        self.dash = "–" if u else "-"
        self.trade = "↔" if u else "<>"
        self.fast = "⚡" if u else "!"
        self.deg = "°" if u else ""
        self.chip = "▣ " if u else ""


def sym(g: Glyphs, kind: str) -> str:
    return {"ok": g.ok, "no": g.no, "part": g.part, "warn": g.warn, "on": g.on, "off": g.off}.get(kind, kind)


def make_textual_theme():
    """Return the XeWay Textual Theme object (imports Textual lazily)."""
    from textual.theme import Theme

    return Theme(
        name="xeway",
        primary="#0087ff",
        secondary="#5f5fff",
        accent="#38a3ff",
        foreground="#d6d8de",
        background="#14161c",
        surface="#1c1f28",
        panel="#232734",
        success="#00d787",
        warning="#ffaf00",
        error="#ff5f5f",
        dark=True,
        variables={
            "block-cursor-foreground": "#ffffff",
            "block-cursor-background": "#0087ff",
            "block-cursor-text-style": "bold",
            "footer-background": "#181b22",
            "footer-key-foreground": "#38a3ff",
            "footer-description-foreground": "#9aa0b0",
            "input-selection-background": "#0087ff 35%",
            "scrollbar": "#343a4d",
            "scrollbar-hover": "#4b5570",
            "scrollbar-active": "#0087ff",
            "scrollbar-background": "#14161c",
            "border": "#2d3344",
            "border-blurred": "#232836",
        },
    )
