# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""Muse Glimmer detection and the server's streaming reader adapter.

The dialect itself lives in ``glimmer_dialect.py``.  This module only connects it to XeWay's configuration and
``frontend.OutputParser``; it does not add an engine grammar or change engine token allowlists.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from serve import glimmer_dialect

ARCH = "muse_glimmer"
ARCH_NAMES = frozenset((ARCH, "muse-glimmer", "museglimmer", "glimmer", "glimmer1_5", "muse_glimmer_1_5"))
END_TEXTS = (glimmer_dialect.EOT,)
EOS_TEXTS = ("<|end_of_text|>",)
TEMPLATE_PATH = Path(__file__).resolve().parent / "fixtures" / "glimmer" / "chat_template.jinja"


def _gguf_architecture(path: str | Path | None) -> str:
    """Read only the GGUF metadata header, reusing the serve package's bounded reader."""
    from serve.ernie5_5_kind import _gguf_architecture as read
    return read(path)


def native_dir(cfg: dict | None) -> Path | None:
    """Resolve the checkpoint named by --native or cfg.model, without opening model weights."""
    if not isinstance(cfg, dict):
        return None
    cwd = cfg.get("cwd") or "."
    args = [str(x) for x in (cfg.get("args") or ())]
    raw = None
    for i in range(len(args) - 1):
        if args[i] == "--native":
            raw = args[i + 1]
            break
    if not raw and isinstance(cfg.get("model"), str):
        raw = cfg["model"]
    if not raw:
        return None
    return Path(raw if os.path.isabs(raw) else os.path.abspath(os.path.join(cwd, raw)))


def is_glimmer_dir(path: str | Path | None) -> bool:
    """Whether a checkpoint config names Muse Glimmer."""
    if not path:
        return False
    config = Path(path) / "config.json"
    if not config.is_file():
        return False
    try:
        data = json.loads(config.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(data, dict):
        return False
    if str(data.get("model_type") or "").lower() in ARCH_NAMES:
        return True
    architectures = data.get("architectures") or []
    if isinstance(architectures, str):
        architectures = [architectures]
    return any("glimmer" in str(name).lower() for name in architectures)


def is_glimmer_gguf(path: str | Path | None) -> bool:
    return _gguf_architecture(path).lower() in ARCH_NAMES


def is_glimmer(cfg: dict | None) -> bool:
    """Whether a run config targets Muse Glimmer, by architecture, checkpoint, or model name."""
    if not isinstance(cfg, dict):
        return False
    for key in ("arch", "model_type"):
        if str(cfg.get(key) or "").lower() in ARCH_NAMES:
            return True
    name = str(cfg.get("model_name") or cfg.get("model") or "").lower()
    if "glimmer" in name:
        return True
    directory = native_dir(cfg)
    if is_glimmer_dir(directory) or is_glimmer_gguf(directory):
        return True
    tokenizer = cfg.get("tokenizer")
    return isinstance(tokenizer, (str, Path)) and is_glimmer_dir(tokenizer)


def pick_template(path: str | Path | None) -> tuple[Path, bool]:
    """Use the pack's ATEM template when present, otherwise the owned upstream-derived asset."""
    candidate = Path(path) if path is not None else TEMPLATE_PATH
    try:
        if candidate.is_file() and glimmer_dialect.is_glimmer_template(candidate.read_text(encoding="utf-8")):
            return candidate, False
    except (OSError, UnicodeError):
        pass
    return TEMPLATE_PATH, True


def end_ids(tokenizer) -> set[int]:
    """The end-of-turn token; <|eom|> is a message separator and must not end generation."""
    ids: set[int] = set()
    for text in END_TEXTS:
        try:
            got = tokenizer.encode(text, parse_special=True)
        except (KeyError, ValueError):
            continue
        if len(got) == 1:
            ids.add(int(got[0]))
    return ids


def suppressed_ids(tokenizer) -> set[int]:
    """EOS control tokens to consume without exposing them as answer text.

    EOT remains the only default stop ID.  If a model emits EOS before EOT, the token is still part of the raw
    generation but is not a user-visible message; EOM is deliberately excluded because the dialect needs it to
    separate messages.  An explicit stop override wins because the caller subtracts the active stop set.
    """
    special = getattr(tokenizer, "special_ids", None) or {}
    ids = {int(v) for k, v in special.items() if k == "tokenizer.ggml.eos_token_id"}
    for text in EOS_TEXTS:
        try:
            got = tokenizer.encode(text, parse_special=True)
        except (KeyError, ValueError):
            continue
        if len(got) == 1:
            ids.add(int(got[0]))
    return ids - end_ids(tokenizer)


class Reader:
    """Route Glimmer channels directly and ATEM XML through the server's OutputParser."""

    def __init__(self, parser: Any, *, commentary: bool = False):
        from serve.frontend import Event
        self._parser = parser
        thinking = bool(getattr(parser, "thinking", getattr(parser, "state", "reasoning") == "reasoning"))
        self._parser.state = "content"
        self._dialect = glimmer_dialect.GlimmerDialect(thinking=thinking, commentary=commentary)
        self.wrap_up = ("\n\nI have thought about this long enough; time to give my answer.\n" +
                        glimmer_dialect.EOM + glimmer_dialect.ASSISTANT + " to=user" + glimmer_dialect.MESSAGE)
        self.wrap_up_short = (glimmer_dialect.EOM + glimmer_dialect.ASSISTANT + " to=user" +
                              glimmer_dialect.MESSAGE)
        self.think_open = " to=self" + glimmer_dialect.MESSAGE
        self.think_close = glimmer_dialect.EOM
        self._event = Event

    @property
    def state(self) -> str:
        return "reasoning" if self._dialect.reasoning_now else "content"

    @property
    def reasoning_now(self) -> bool:
        return self._dialect.reasoning_now

    @property
    def buf(self) -> str:
        return self._dialect.buf or getattr(self._parser, "buf", "")

    @property
    def auto_in_content(self) -> bool:
        return self._dialect.state == "content" and getattr(self._parser, "state", "content") == "content"

    @property
    def auto_safe_boundary(self) -> bool:
        return (not self._dialect.buf and not getattr(self._parser, "buf", "")
                and getattr(self._parser, "state", "content") == "content"
                and not getattr(self._parser, "pending", False))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._parser, name)

    def _dispatch(self, events: list[tuple]) -> list[Any]:
        out: list[Any] = []
        for event in events:
            kind, text = event[0], event[1]
            if kind in ("reasoning", "content"):
                if text:
                    out.append(self._event(kind, text))
            elif kind == "call" and text:
                out.extend(self._parser.feed(text))
        return out

    def _error(self, error: Exception) -> list[Any]:
        notes = getattr(self._parser, "notes", None)
        if isinstance(notes, list):
            notes.append(f"glimmer protocol error: {error}")
        remaining = self._dialect.buf
        self._dialect.buf = ""
        self._dialect.state = "content"
        return [self._event("content", remaining)] if remaining else []

    def feed(self, text: str) -> list[Any]:
        try:
            return self._dispatch(self._dialect.feed(text))
        except glimmer_dialect.ProtocolError as error:
            return self._error(error)

    def finish(self, reason: str | None = None, *args: Any, **kwargs: Any) -> list[Any]:
        try:
            out = self._dispatch(self._dialect.finish(reason))
        except glimmer_dialect.ProtocolError as error:
            out = self._error(error)
        out.extend(self._parser.finish(reason, *args, **kwargs))
        return out


GlimmerReader = Reader
