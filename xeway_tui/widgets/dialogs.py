"""Modal dialogs: ConfirmModal, InputModal, HelpModal."""
from __future__ import annotations

from typing import Callable

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Static

from ..theme import Glyphs

HELP_SECTIONS = [
    ("Global", [
        ("1 - 6", "Switch section (Dashboard, Installed, Catalog, Presets, Bench, Logs)"),
        ("n", "Open unified Setup wizard"),
        ("Ctrl+P", "Open Command Palette (fuzzy search actions & models)"),
        ("U", "Check GitHub Releases and update XeWay"),
        ("Tab / Shift+Tab", "Move focus between navigation and panes"),
        ("?", "Open this help dialog"),
        ("q / Ctrl+C", "Quit TUI (running servers stay alive)"),
    ]),
    ("1 Dashboard", [
        ("s", "Stop selected server"),
        ("r", "Restart selected server"),
        ("e", "Edit selected server in Setup wizard"),
        ("l / Enter", "Jump to selected server's log"),
        ("o", "Toggle router (single port for all models)"),
    ]),
    ("2 Installed", [
        ("Enter", "Start selected model"),
        ("s", "Stop running model"),
        ("e", "Configure settings in Setup wizard"),
        ("p", "Save current settings as a preset"),
        ("u", "Update model files from Hub"),
        ("c", "Check Hugging Face Hub for updates"),
        ("x", "Remove model config (and optionally files)"),
    ]),
    ("3 Catalog", [
        ("/", "Filter families, models, and quants"),
        ("← → / Tab", "Move between Families › Models › Quants"),
        ("Enter", "Configure selected quant in Setup wizard"),
        ("i", "Download / install selected quant"),
        ("r", "Refresh quant list from Hugging Face"),
    ]),
    ("4 Presets", [
        ("Enter", "Start selected preset"),
        ("e", "Edit preset in Setup wizard"),
        ("x", "Delete preset"),
        ("n", "New setup"),
    ]),
    ("5 Bench", [
        ("Controls", "Choose model, test, concurrency, rounds, and comparison toggle"),
        ("Start / Stop", "Start benchmark run or stop an active run"),
        ("x", "Delete selected benchmark result"),
    ]),
    ("6 Logs", [
        ("Tabs", "Switch between Activity log and any server log"),
        ("w", "Toggle line wrapping"),
        ("f", "Toggle auto-follow tail"),
        ("/", "Filter visible log lines"),
        ("G", "Jump to end of log"),
    ]),
    ("Setup Wizard", [
        ("Step Rail", "Click or Tab to step rail to jump directly to any applicable step"),
        ("Enter / Next", "Advance to next step"),
        ("Esc / Back", "Go to previous step (or cancel setup)"),
        ("Ctrl+X", "Leave setup without saving"),
    ]),
    ("Symbols", [
        ("✓", "Fits entirely in VRAM"),
        ("~", "Fits with RAM or SSD spillover"),
        ("✗", "Does not fit / blocked"),
        ("● / ○", "Running / stopped or installed"),
        ("↔ / ⚡", "Speed vs quality trade-off (Review step)"),
    ]),
]


class ConfirmModal(ModalScreen[str | None]):
    """Modal confirmation dialog with Cancel (default) and one or more action buttons."""

    BINDINGS = [
        ("escape", "cancel", "Cancel"),
        ("left", "focus_previous", "Previous"),
        ("right", "focus_next", "Next"),
    ]

    def __init__(self, title: str, lines: list[str], buttons: list[tuple[str, str, str]], **kwargs):
        super().__init__(**kwargs)
        self._title = title
        self._lines = lines
        self._buttons = buttons  # [(key, label, style)]

    def compose(self) -> ComposeResult:
        variant_map = {"ok": "success", "warn": "warning", "bad": "error", "accent": "primary"}
        with Vertical(id="confirm-dialog"):
            yield Static(self._title, id="confirm-title")
            with VerticalScroll(id="confirm-body"):
                yield Static("\n".join(self._lines))
            with Horizontal(id="confirm-buttons"):
                yield Button("Cancel", id="btn-cancel", variant="default")
                for key, label, style in self._buttons:
                    yield Button(label, id=f"btn-{key}", variant=variant_map.get(style, "primary"))

    def on_mount(self) -> None:
        self.query_one("#btn-cancel", Button).focus()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        if bid == "btn-cancel":
            self.dismiss(None)
        elif bid.startswith("btn-"):
            self.dismiss(bid[4:])

    def action_cancel(self) -> None:
        self.dismiss(None)


class InputModal(ModalScreen[str | None]):
    """Modal single-line text input dialog with optional validation callback."""

    BINDINGS = [("escape", "cancel", "Cancel")]

    def __init__(
        self,
        title: str,
        prompt: str,
        default: str = "",
        max_length: int = 64,
        validator: Callable[[str], str | None] | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._title = title
        self._prompt = prompt
        self._default = default
        self._max_length = max_length
        self._validator = validator

    def compose(self) -> ComposeResult:
        with Vertical(id="input-dialog"):
            yield Static(self._title, id="input-title")
            yield Static(self._prompt)
            yield Input(value=self._default, max_length=self._max_length, id="modal-input")
            yield Static("", id="input-error")
            with Horizontal(id="input-buttons"):
                yield Button("Cancel", id="btn-cancel", variant="default")
                yield Button("OK", id="btn-ok", variant="primary")

    def on_mount(self) -> None:
        inp = self.query_one("#modal-input", Input)
        inp.focus()
        inp.cursor_position = len(inp.value)

    def _submit(self) -> None:
        val = self.query_one("#modal-input", Input).value.strip()
        if self._validator is not None:
            err = self._validator(val)
            if err:
                self.query_one("#input-error", Static).update(f"✗ {err}")
                return
        self.dismiss(val)

    def on_input_submitted(self, _event: Input.Submitted) -> None:
        self._submit()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "btn-ok":
            self._submit()
        else:
            self.dismiss(None)

    def action_cancel(self) -> None:
        self.dismiss(None)


class HelpModal(ModalScreen[None]):
    """Scrollable keyboard & mouse reference dialog."""

    BINDINGS = [
        ("escape", "close", "Close"),
        ("q", "close", "Close"),
        ("?", "close", "Close"),
    ]

    def __init__(self, version: str, glyphs: Glyphs, **kwargs):
        super().__init__(**kwargs)
        self._version = version
        self._g = glyphs

    def compose(self) -> ComposeResult:
        lines: list[str] = [
            f"[bold #5f5fff]{self._g.chip}XeWay[/] [dim]{self._version}[/]  —  Local LLM inference on Intel Arc GPUs\n"
        ]
        for section, items in HELP_SECTIONS:
            lines.append(f"[bold #38a3ff]{section.upper()}[/]")
            for k, desc in items:
                lines.append(f"  [bold #38a3ff]{k:<18}[/] {desc}")
            lines.append("")
        with Vertical(id="help-dialog"):
            yield Static("Keyboard & Mouse Reference", id="help-title")
            with VerticalScroll(id="help-scroll"):
                yield Static("\n".join(lines))
            with Horizontal(id="confirm-buttons"):
                yield Button("Close (Esc)", id="btn-close", variant="primary")

    def on_button_pressed(self, _event: Button.Pressed) -> None:
        self.dismiss(None)

    def action_close(self) -> None:
        self.dismiss(None)
