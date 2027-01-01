#!/usr/bin/env python3
"""Capture screenshots of XeWay's Textual TUI using Textual's headless run_test() + export_screenshot().

    python3 tools/screenshots/tui_shot.py [OUTDIR]      (default docs/screenshots)
"""
from __future__ import annotations

import asyncio
import importlib.machinery
import importlib.util
from pathlib import Path
import sys

X_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(X_DIR))

loader = importlib.machinery.SourceFileLoader("xeway", str(X_DIR / "xeway"))
spec = importlib.util.spec_from_loader("xeway", loader)
X = importlib.util.module_from_spec(spec)
sys.modules["xeway"] = X
loader.exec_module(X)

from xeway_tui import app as A  # noqa: E402
from xeway_tui.theme import Glyphs  # noqa: E402

SIZE = (132, 38)


def _redact(svg: str) -> str:
    home = str(Path.home())
    return svg.replace(home, "~")


async def capture(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    app = A.XeWayApp(X, Glyphs(True), start_live=False)
    app.live.poll()
    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause(0.1)
        for key, name in [
            ("1", "running"),
            ("2", "installed"),
            ("3", "models"),
            ("4", "presets"),
            ("5", "bench"),
            ("6", "logs"),
        ]:
            await pilot.press(key)
            await pilot.pause(0.15)
            path = out / f"tui-{name}.svg"
            path.write_text(_redact(app.export_screenshot()), encoding="utf-8")
            print("wrote", path, flush=True)

        await pilot.press("n")
        await pilot.pause(0.15)
        path = out / "tui-setup.svg"
        path.write_text(_redact(app.export_screenshot()), encoding="utf-8")
        print("wrote", path, flush=True)


def main() -> int:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else X_DIR / "docs/screenshots"
    asyncio.run(capture(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
