"""XeWay's terminal interface (Textual).  Entry point: app.run(xeway_module)."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys


def _attach_tui_venv() -> None:
    """If Textual is not in the active Python, expose pure-Python packages from <repo>/.tui-venv."""
    if importlib.util.find_spec("textual") is not None:
        return
    venv = Path(__file__).resolve().parents[1] / ".tui-venv"
    if not venv.is_dir():
        return
    for sp in sorted(venv.glob("lib/python*/site-packages")):
        s = str(sp)
        if s not in sys.path:
            sys.path.append(s)


_attach_tui_venv()
