# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""Muse Glimmer's ATEM chat dialect and media markers.

The generation prompt ends at ``<|start|>assistant``.  The model then writes one or more messages::

    to=self<|message|>reasoning<|eom|>
    <|start|>assistant to=user<|message|>answer<|eot|>
    <|start|>assistant to=tool<|message|><atem:function_calls>...<|eom|>

``GlimmerDialect`` turns those channels into typed chunks.  Tool chunks contain the Qwen XML incrementally, so the
server's ``OutputParser`` still owns schema typing, declared-tool checks, and streamed arguments.  This is a parser,
not a constrained grammar: accepting a call here says nothing about grammar-constrained decoding.

The media helpers follow MuseGlimmerProcessor: an image is ``image_start + image * n + image_end``; a video is
``video_start`` followed by timestamped ``video * n`` runs, separators, and ``video_end``.  All spellings are
parameters, and the token-ID form only replaces markers that were encoded as special tokens.  Literal marker text in
a message therefore stays literal.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import json
import re
from typing import Any, Iterable

START = "<|start|>"
ASSISTANT = START + "assistant"
MESSAGE = "<|message|>"
EOM = "<|eom|>"
EOT = "<|eot|>"
SELF = "self"
USER = "user"
COMMENTARY = "commentary"

ATEM_CALLS = "<atem:function_calls>"
ATEM_CALLS_END = "</atem:function_calls>"
ATEM_INVOKE = "<atem:invoke"
ATEM_INVOKE_END = "</atem:invoke>"
ATEM_PARAMETER = "<atem:parameter"
ATEM_PARAMETER_END = "</atem:parameter>"
TOOL_OUTPUT = "<tool_output"
TOOL_OUTPUT_END = "</tool_output>"

IMAGE_MARKER = "<|patch|>"
VIDEO_MARKER = "<|video|>"
IMAGE_START = "<|image_start|>"
IMAGE_END = "<|image_end|>"
VIDEO_START = "<|vid_start|>"
VIDEO_END = "<|vid_end|>"
VIDEO_SEPARATOR = "<|vid_frame_separator|>"
TIMESTAMP_FORMAT = "Time: {timestamp:.1f}s"


def is_glimmer_template(source: str | None) -> bool:
    """Whether `source` is the Muse Glimmer ATEM template (the upstream detection rule)."""
    if not source:
        return False
    return ATEM_CALLS in source and EOM in source


detect_template = is_glimmer_template


@dataclass(frozen=True)
class MediaMarkers:
    """The marker spellings used by the template and by media expansion."""

    image: str = IMAGE_MARKER
    video: str = VIDEO_MARKER
    image_start: str = IMAGE_START
    image_end: str = IMAGE_END
    video_start: str = VIDEO_START
    video_end: str = VIDEO_END
    video_separator: str = VIDEO_SEPARATOR
    timestamp_format: str = TIMESTAMP_FORMAT

    @property
    def image_marker(self) -> str:
        return self.image

    @property
    def video_marker(self) -> str:
        return self.video

    @property
    def image_pad(self) -> str:
        return self.image

    @property
    def video_pad(self) -> str:
        return self.video

    def template_kwargs(self) -> dict[str, str]:
        return {"image_marker": self.image, "video_marker": self.video}


DEFAULT_MEDIA = MediaMarkers()
_MEDIA_FIELDS = frozenset(MediaMarkers.__dataclass_fields__)
MEDIA_KWARG_KEYS = frozenset((*_MEDIA_FIELDS, "image_marker", "video_marker", "frame_timestamp_format",
                              "media_markers", "_media_markers"))


def media_markers(value: MediaMarkers | dict[str, Any] | None = None, *, base: MediaMarkers = DEFAULT_MEDIA,
                  **overrides: Any) -> MediaMarkers:
    """Make a marker set, accepting both ``image``/``video`` and ``image_marker``/``video_marker`` spellings."""
    values: dict[str, Any] = {}
    if isinstance(value, MediaMarkers):
        base = value
    elif isinstance(value, dict):
        values.update(value)
    elif value is not None:
        raise TypeError("media markers must be a MediaMarkers or a dict")
    values.update(overrides)
    aliases = {"image_marker": "image", "video_marker": "video", "start": "image_start", "end": "image_end",
               "video_sep": "video_separator", "frame_timestamp_format": "timestamp_format"}
    cleaned = {}
    for key, item in values.items():
        key = aliases.get(key, key)
        if key not in _MEDIA_FIELDS:
            raise ValueError(f"unknown Glimmer media marker {key!r}")
        if not isinstance(item, str):
            raise TypeError(f"Glimmer media marker {key} must be a string")
        cleaned[key] = item
    out = replace(base, **cleaned)
    if not out.image or not out.video or out.image == out.video:
        raise ValueError("Glimmer image and video markers must be non-empty and distinct")
    return out


def media_from_kwargs(kwargs: dict[str, Any] | None, base: MediaMarkers = DEFAULT_MEDIA) -> MediaMarkers:
    """The request's optional marker overrides, without mutating its template kwargs."""
    kwargs = kwargs or {}
    raw = kwargs.get("media_markers", kwargs.get("_media_markers"))
    out = media_markers(raw, base=base) if raw is not None else base
    overrides = {key: kwargs[key] for key in _MEDIA_FIELDS if key in kwargs}
    overrides.update({key: kwargs[key] for key in ("image_marker", "video_marker", "frame_timestamp_format")
                      if key in kwargs})
    return media_markers(overrides, base=out) if overrides else out


def require_engine_media_markers(markers: MediaMarkers) -> MediaMarkers:
    """Reject pad spellings the C++ GENI scanner cannot recognize.

    Boundary, separator and timestamp spellings are ordinary prompt text and may be customized.  The image/video pad
    IDs are different: the engine currently looks up only ``<|patch|>`` and ``<|video|>`` at startup.
    """
    if markers.image != IMAGE_MARKER or markers.video != VIDEO_MARKER:
        raise ValueError("custom Glimmer image/video pad markers are not supported by the engine; "
                         f"use {IMAGE_MARKER} and {VIDEO_MARKER}")
    return markers


def _count(value: Any) -> int:
    if isinstance(value, (tuple, list)) and len(value) == 2 and not isinstance(value[0], (int, float)):
        value = value[1]
    elif isinstance(value, (tuple, list)) and len(value) == 2 and isinstance(value[1], int):
        value = value[1]
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"media token count must be a non-negative integer, not {value!r}")
    return value


def image_expansion(count: int, markers: MediaMarkers = DEFAULT_MEDIA) -> str:
    """One image marker's replacement: boundary, one patch token per merged patch, boundary."""
    return markers.image_start + markers.image * _count(count) + markers.image_end


@dataclass(frozen=True)
class VideoGroup:
    """One timestamped run of video tokens."""

    timestamp: Any = 0.0
    tokens: int = 0
    prefix: str | None = None


def _group(value: Any) -> VideoGroup:
    if isinstance(value, VideoGroup):
        out = value
    elif isinstance(value, dict):
        tokens = value.get("tokens", value.get("count", value.get("n", 0)))
        out = VideoGroup(value.get("timestamp", value.get("time", value.get("ts", 0.0))),
                         _count(tokens), value.get("prefix", value.get("text")))
    elif isinstance(value, (tuple, list)) and len(value) in (2, 3):
        out = VideoGroup(value[0], value[1], value[2] if len(value) == 3 else None)
    else:
        raise ValueError(f"invalid Glimmer video group {value!r}")
    return VideoGroup(out.timestamp, _count(out.tokens), out.prefix)


def _groups(value: Any) -> list[VideoGroup]:
    if isinstance(value, dict) and "groups" in value:
        value = value["groups"]
    if isinstance(value, VideoGroup):
        value = [value]
    try:
        return [_group(item) for item in value]
    except TypeError:
        raise ValueError(f"invalid Glimmer video groups {value!r}") from None


def _timestamp(group: VideoGroup, markers: MediaMarkers) -> str:
    if group.prefix is not None:
        return group.prefix
    try:
        return markers.timestamp_format.format(timestamp=float(group.timestamp))
    except (KeyError, IndexError, TypeError, ValueError):
        try:
            return markers.timestamp_format.format(timestamp=group.timestamp)
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid Glimmer timestamp format {markers.timestamp_format!r}") from exc


def video_expansion(groups: Iterable[Any], markers: MediaMarkers = DEFAULT_MEDIA) -> str:
    """One video marker's replacement, including its timestamps and temporal separators."""
    items = [_group(item) for item in groups]
    if not items:
        return markers.video_start + markers.video_end
    out = [markers.video_start]
    for i, group in enumerate(items):
        out.append(_timestamp(group, markers))
        out.append(markers.video * group.tokens)
        out.append(markers.video_separator if i + 1 < len(items) else markers.video_end)
    return "".join(out)


def _group_spec(value: Any) -> bool:
    """Whether `value` is one group, rather than a nested sequence of groups."""
    if isinstance(value, VideoGroup):
        return True
    if isinstance(value, dict):
        return "groups" not in value
    return (isinstance(value, (tuple, list)) and len(value) in (2, 3)
            and isinstance(value[1], int) and not isinstance(value[1], bool)
            and not isinstance(value[0], (VideoGroup, dict, tuple, list)))


def _video_list(videos: Iterable[Any] | None) -> list[list[VideoGroup]]:
    if videos is None:
        return []
    values: list[Any]
    if isinstance(videos, dict) and "groups" in videos:
        values = [videos]
    elif _group_spec(videos):
        values = [[videos]]
    else:
        values = list(videos)
        # A flat sequence of groups is one video; nested sequences are one entry per video marker.
        if values and all(_group_spec(value) for value in values):
            values = [values]
    return [_groups(value) for value in values]


def expand_media_text(prompt: str, images: Iterable[Any] = (), videos: Iterable[Any] | None = None, *,
                      markers: MediaMarkers = DEFAULT_MEDIA, plain: Iterable[tuple[int, int]] = ()) -> str:
    """Replace image/video markers in a rendered prompt, leaving spans in `plain` untouched.

    `images` contains counts (or the server's ``(path, count)`` pairs).  `videos` contains one iterable of
    ``(timestamp, count)`` groups per video marker.  A flat group sequence denotes one video.
    """
    counts = [_count(value) for value in images]
    video_items = _video_list(videos)
    spans = sorted((int(a), int(b)) for a, b in plain)
    spellings = sorted((markers.image, markers.video), key=len, reverse=True)
    markers_re = re.compile("|".join(re.escape(m) for m in spellings))
    out: list[str] = []
    cursor = 0
    image_at = video_at = 0

    def is_plain(at: int) -> bool:
        return any(a <= at < b for a, b in spans)

    for match in markers_re.finditer(prompt):
        if is_plain(match.start()):
            continue
        out.append(prompt[cursor:match.start()])
        if match.group(0) == markers.image:
            if image_at >= len(counts):
                raise ValueError("the prompt has more image markers than encoded images")
            out.append(image_expansion(counts[image_at], markers))
            image_at += 1
        else:
            if video_at >= len(video_items):
                raise ValueError("the prompt has more video markers than encoded videos")
            out.append(video_expansion(video_items[video_at], markers))
            video_at += 1
        cursor = match.end()
    out.append(prompt[cursor:])
    if image_at != len(counts) or video_at != len(video_items):
        raise ValueError("the prompt and its media do not match")
    return "".join(out)


def _encoded(callback, text: str) -> list[int]:
    return list(callback(text)) if text else []


def _one(callback, text: str, what: str) -> int:
    ids = _encoded(callback, text)
    if len(ids) != 1:
        raise ValueError(f"Glimmer {what} must encode as one special token, got {len(ids)} tokens")
    return ids[0]


def _token_encoder(tokenizer, parse_special: bool):
    def encode(text: str) -> list[int]:
        return tokenizer.encode(text, parse_special=parse_special)
    return encode


def expand_media_ids(ids: Iterable[int], images: Iterable[Any] = (), videos: Iterable[Any] | None = None, *,
                     markers: MediaMarkers = DEFAULT_MEDIA, encode_special=None, encode_text=None,
                     tokenizer=None) -> list[int]:
    """Expand special-marker token IDs without re-encoding the surrounding prompt.

    ``encode_special`` and ``encode_text`` are the tokenizer's special and ordinary text encoders.  ``tokenizer`` is
    a convenience alternative.  Image and video marker/pad spellings must each be one special token; boundaries may
    be multiple tokens.  Counts are checked in both directions, as in the existing image-pad path.
    """
    if encode_special is None:
        if tokenizer is None:
            raise TypeError("expand_media_ids needs encode_special or tokenizer")
        encode_special = _token_encoder(tokenizer, True)
    if encode_text is None:
        encode_text = _token_encoder(tokenizer, False) if tokenizer is not None else encode_special
    counts = [_count(value) for value in images]
    video_items = _video_list(videos)
    image_id = _one(encode_special, markers.image, "image marker")
    try:
        video_id = _one(encode_special, markers.video, "video marker")
    except (KeyError, ValueError):
        if video_items:
            raise
        video_id = None             # an image-only tokenizer need not know the video spelling
    image_start = _encoded(encode_special, markers.image_start)
    image_end = _encoded(encode_special, markers.image_end)
    out: list[int] = []
    image_at = video_at = 0
    for token in ids:
        if token == image_id:
            if image_at >= len(counts):
                raise ValueError("the prompt has more image markers than encoded images")
            out.extend(image_start)
            out.extend([image_id] * counts[image_at])
            out.extend(image_end)
            image_at += 1
        elif token == video_id:
            if video_at >= len(video_items):
                raise ValueError("the prompt has more video markers than encoded videos")
            groups = video_items[video_at]
            video_start = _encoded(encode_special, markers.video_start)
            video_end = _encoded(encode_special, markers.video_end)
            video_separator = _encoded(encode_special, markers.video_separator)
            out.extend(video_start)
            if not groups:
                out.extend(video_end)
            for i, group in enumerate(groups):
                out.extend(_encoded(encode_text, _timestamp(group, markers)))
                out.extend([video_id] * group.tokens)
                out.extend(video_separator if i + 1 < len(groups) else video_end)
            video_at += 1
        else:
            out.append(token)
    if image_at != len(counts) or video_at != len(video_items):
        raise ValueError("the prompt and its media do not match")
    return out


# Private-use marks are restored after rendering and encoded as ordinary text.  Keep these clear of frontend's
# F0E01..F0E10 marks and of the control-mark range it allocates dynamically.
LITERAL_MARK0 = 0xF1000


def marker_literal_tags(markers: MediaMarkers = DEFAULT_MEDIA) -> dict[str, str]:
    """Marker spellings that must be plain text when a caller writes them inside a message."""
    values = {markers.image, markers.video, markers.image_start, markers.image_end, markers.video_start,
              markers.video_end, markers.video_separator, START, MESSAGE, EOM, EOT, ATEM_CALLS, ATEM_CALLS_END,
              ATEM_INVOKE, ATEM_INVOKE_END, ATEM_PARAMETER, ATEM_PARAMETER_END, TOOL_OUTPUT, TOOL_OUTPUT_END}
    values.discard("")
    ordered = sorted(values, key=lambda value: (-len(value), value))
    return {text: chr(LITERAL_MARK0 + i) for i, text in enumerate(ordered)}


def extend_literal_tags(tags: dict[str, str], markers: MediaMarkers = DEFAULT_MEDIA) -> dict[str, str]:
    """Add a request's marker spellings without reusing any mark in `tags`."""
    out = dict(tags)
    used = set(out.values())
    next_mark = max((ord(mark) for mark in used), default=LITERAL_MARK0 - 1) + 1
    for text in marker_literal_tags(markers):
        if text in out:
            continue
        while chr(next_mark) in used:
            next_mark += 1
        out[text] = chr(next_mark)
        used.add(out[text])
        next_mark += 1
    return dict(sorted(out.items(), key=lambda item: -len(item[0])))


literal_tags = marker_literal_tags


def normalize_effort(value: Any = None, *, pinned: bool = True) -> str:
    """Map an effort name to the pinned numeric-budget template or the upstream string template."""
    if not pinned:
        if value is None or value == "":
            return "high"
        if value is False:
            return "none"
        if value is True:
            return "high"
        key = str(value).strip().lower()
        return {"off": "none", "disabled": "none", "false": "none", "0": "none", "minimal": "low", "min": "low",
                "xhigh": "high", "max": "high", "maximum": "high", "auto": "high", "default": "high"}.get(key, key)
    if value is None or value == "":
        return "xhigh"
    if value is False:
        return "none"
    if value is True:
        return "xhigh"
    key = str(value).strip().lower()
    return {"off": "none", "disabled": "none", "false": "none", "0": "none", "minimal": "low", "min": "low",
            "max": "xhigh", "maximum": "xhigh", "auto": "xhigh", "default": "xhigh"}.get(key, key)


def template_kwargs(kwargs: dict[str, Any] | None, *, pinned: bool = True) -> dict[str, Any]:
    """Translate server kwargs to the selected Glimmer template's reasoning option."""
    out = dict(kwargs or {})
    out.pop("media_markers", None)
    out.pop("_media_markers", None)
    if not pinned:
        effort = out.pop("reasoning_effort", None)
        if "reasoning_strength" not in out:
            if effort is not None and effort != "":
                out["reasoning_strength"] = normalize_effort(effort, pinned=False)
            elif out.get("enable_thinking") is False:
                out["reasoning_strength"] = "none"
        out.setdefault("bos_token", "")
        out.setdefault("eos_token", "")
        return out
    out.pop("reasoning_strength", None)     # the older fallback template's spelling, not the pinned artifact's
    if out.get("enable_thinking") is False:
        raise ValueError("Muse Glimmer's pinned template has no thinking-off mode; use low, medium, high or xhigh")
    effort = out.get("reasoning_effort")
    if effort is not None and effort != "":
        level = normalize_effort(effort, pinned=True)
        if level not in ("low", "medium", "high", "xhigh"):
            raise ValueError(f"unknown Muse Glimmer reasoning effort {effort!r}: use low, medium, high or xhigh")
        out["reasoning_effort"] = level
    else:
        out["reasoning_effort"] = "xhigh"
    out.setdefault("bos_token", "")
    out.setdefault("eos_token", "")
    return out


def replace_template_markers(prompt: str, markers: MediaMarkers = DEFAULT_MEDIA) -> str:
    """Apply custom media spellings after the pinned template renders its hard-coded markers.

    The template escapes marker-like text in caller content before this replacement, so only its generated media
    placeholders change.  Boundary and timestamp spellings are used later by image_expansion/video_expansion.
    """
    if markers.image == DEFAULT_MEDIA.image and markers.video == DEFAULT_MEDIA.video:
        return prompt
    names = (DEFAULT_MEDIA.image, DEFAULT_MEDIA.video)
    pattern = re.compile("|".join(re.escape(name) for name in sorted(names, key=len, reverse=True)))
    replacement = {DEFAULT_MEDIA.image: markers.image, DEFAULT_MEDIA.video: markers.video}
    return pattern.sub(lambda match: replacement[match.group(0)], prompt)


def prepare_messages(messages: list[dict]) -> list[dict]:
    """Normalize history for the upstream Jinja: mapping arguments and named tool results."""
    by_id: dict[str, str] = {}
    for message in messages:
        if not isinstance(message, dict):
            continue
        for call in message.get("tool_calls") or []:
            if not isinstance(call, dict):
                continue
            fn = call.get("function") if isinstance(call.get("function"), dict) else call
            ident = call.get("id", call.get("_call_id"))
            if isinstance(ident, str) and isinstance(fn, dict) and isinstance(fn.get("name"), str):
                by_id[ident] = fn["name"]
    out: list[dict] = []
    pending: list[dict] = []
    tool_at = 0
    for original in messages:
        if not isinstance(original, dict):
            out.append(original)
            continue
        message = dict(original)
        role = message.get("role")
        if role == "assistant":
            pending = list(message.get("tool_calls") or [])
            tool_at = 0
            calls = []
            changed = False
            for call in pending:
                if not isinstance(call, dict):
                    calls.append(call)
                    continue
                fn = call.get("function") if isinstance(call.get("function"), dict) else call
                if not isinstance(fn, dict) or not isinstance(fn.get("arguments"), str):
                    calls.append(call)
                    continue
                raw = fn["arguments"]
                try:
                    args = json.loads(raw) if raw.strip() else {}
                except ValueError:
                    args = {"arguments": raw}
                if not isinstance(args, dict):
                    args = {"arguments": raw}
                new_fn = {**fn, "arguments": args}
                calls.append({**call, "function": new_fn} if "function" in call else new_fn)
                changed = True
            if changed:
                message["tool_calls"] = calls
        elif role == "tool":
            if not message.get("name"):
                ident = message.get("tool_call_id", message.get("_call_id"))
                name = by_id.get(ident) if isinstance(ident, str) else None
                if name is None and tool_at < len(pending):
                    call = pending[tool_at]
                    fn = (call.get("function")
                          if isinstance(call, dict) and isinstance(call.get("function"), dict) else call)
                    if isinstance(fn, dict) and isinstance(fn.get("name"), str):
                        name = fn["name"]
                if name:
                    message["name"] = name
            tool_at += 1
        else:
            pending, tool_at = [], 0
        out.append(message)
    return out


def to_glimmer_force(force: str | None) -> str | None:
    """Translate the server's Qwen forced-call opener to Glimmer's native opening."""
    if not force:
        return force
    if force.startswith((ASSISTANT, " to=", MESSAGE)):
        return force
    match = re.search(r"<function=([^>\n]+)>", force)
    name = match.group(1).strip() if match else ""
    if not name:
        return " to="
    if any(c.isspace() or c in '<>"' for c in name):
        raise ValueError(f"Glimmer forced-call tool name {name!r} contains whitespace, angle brackets, "
                         "or a double quote")
    return f' to={name}{MESSAGE}{ATEM_CALLS}\n<atem:invoke name="{name}">\n'


# ----------------------------------------------------------------------------------------------------- output reader

class ProtocolError(ValueError):
    """A reply that does not follow the Glimmer channel or ATEM framing."""


_INVOKE_RE = re.compile(r"^<atem:invoke\s+name\s*=\s*([\"'])(.*?)\1\s*>$", re.DOTALL)
_PARAMETER_RE = re.compile(r"^<atem:parameter\s+name\s*=\s*([\"'])(.*?)\1\s*>$", re.DOTALL)
_MAX_HEADER = 4096
_MAX_TAG = 8192


def _hold(text: str, tags: tuple[str, ...]) -> int:
    """Length of the suffix that may still become one of `tags`."""
    best = 0
    for tag in tags:
        for size in range(min(len(tag) - 1, len(text)), best, -1):
            if tag.startswith(text[-size:]):
                best = size
                break
    return best


class GlimmerDialect:
    """Incremental recipient/channel reader; one instance per assistant reply.

    Events are ``("reasoning" | "content", text)`` and ``("call", xml_fragment)``.  Call fragments are deliberately
    incremental: the server's OutputParser can announce a tool and stream its arguments before the ATEM block ends.
    """

    def __init__(self, thinking: bool = True, *, commentary: bool = False):
        self.thinking = bool(thinking)
        self.commentary = bool(commentary)
        self.state = "header"       # header | reasoning | content | tool_start | invoke_start | invoke_body |
        self.buf = ""              # param_value | between_invokes | after_tool | between | done
        self.recipient: str | None = None
        self.complete = False
        self.calls = 0
        self._header_started = False
        self._param = ""
        self._finished = False

    @property
    def held(self) -> str:
        return self.buf

    @property
    def reasoning_now(self) -> bool:
        return self.state == "reasoning" and self.thinking

    @property
    def channel(self) -> str:
        if self.state == "reasoning":
            return "reasoning" if self.thinking else "content"
        return "content"

    def _emit_text(self, text: str, out: list[tuple]) -> None:
        if text:
            out.append((self.channel, text))

    def _open_header(self, header: str, out: list[tuple]) -> None:
        header = header.strip()
        if header.startswith(ASSISTANT):
            header = header[len(ASSISTANT):].strip()
        if header.startswith("to="):
            recipient = header[3:].strip()
        elif header.startswith(" to="):
            recipient = header[4:].strip()
        elif not header or header == "assistant":
            recipient = USER
        else:
            # Be tolerant of a tokenizer's space before the recipient marker.
            match = re.search(r"\bto=([^\s]+)", header)
            recipient = match.group(1) if match else header
        self.recipient = recipient or USER
        if self.recipient == SELF:
            self.state = "reasoning"
        elif self.recipient == USER or self.commentary and self.recipient == COMMENTARY:
            self.state = "content"
        else:
            self.state = "tool_start"
        self._header_started = True

    def _header(self, final: bool, out: list[tuple]) -> bool:
        if not self._header_started:
            if self.buf.startswith(ASSISTANT):
                self.buf = self.buf[len(ASSISTANT):]
                self._header_started = True
            elif not final and ASSISTANT.startswith(self.buf):
                return False
            else:
                self._header_started = True
        at = self.buf.find(MESSAGE)
        if at < 0:
            if len(self.buf) > _MAX_HEADER:
                raise ProtocolError("Glimmer message header is too long")
            if final and self.buf:
                self._emit_text(self.buf, out)
                self.buf = ""
                self.state = "done"
            return False
        header, self.buf = self.buf[:at], self.buf[at + len(MESSAGE):]
        self._open_header(header, out)
        return True

    def _between(self, final: bool, out: list[tuple]) -> bool:
        del out
        self.buf = self.buf.lstrip()
        if not self.buf:
            return False
        if self.buf.startswith(ASSISTANT):
            self.buf = self.buf[len(ASSISTANT):]
            self.state = "header"
            self._header_started = True
            return True
        if not final and (ASSISTANT.startswith(self.buf) or START.startswith(self.buf)):
            return False
        # Tolerate a missing repeated start, but never leak its whitespace into the answer.
        self.state = "header"
        self._header_started = True
        return True

    def _plain(self, final: bool, out: list[tuple]) -> bool:
        tags = (EOM, EOT)
        positions = [(self.buf.find(tag), tag) for tag in tags if tag in self.buf]
        if not positions:
            keep = 0 if final else _hold(self.buf, tags)
            cut = len(self.buf) - keep
            if cut:
                self._emit_text(self.buf[:cut], out)
                self.buf = self.buf[cut:]
            return False
        at, tag = min(positions, key=lambda item: item[0])
        self._emit_text(self.buf[:at], out)
        self.buf = self.buf[at + len(tag):]
        if tag == EOT:
            self.state, self.complete = "done", True
            self.buf = ""
        else:
            self.state = "between"
            self.recipient = None
        return True

    def _tool_start(self, final: bool, out: list[tuple]) -> bool:
        del out
        self.buf = self.buf.lstrip()
        if self.buf.startswith(ATEM_CALLS):
            self.buf = self.buf[len(ATEM_CALLS):]
            self.state = "invoke_start"
            return True
        if not final and ATEM_CALLS.startswith(self.buf):
            return False
        raise ProtocolError("a Glimmer tool recipient did not open with <atem:function_calls>")

    def _tag(self, final: bool) -> str | None:
        if ">" not in self.buf:
            if len(self.buf) > _MAX_TAG:
                raise ProtocolError("Glimmer ATEM tag is too long")
            return None
        return self.buf[:self.buf.find(">") + 1]

    def _invoke_start(self, final: bool, out: list[tuple]) -> bool:
        self.buf = self.buf.lstrip()
        if self.buf.startswith(ATEM_CALLS_END):
            if self.calls == 0:
                raise ProtocolError("empty Glimmer ATEM block")
            self.buf = self.buf[len(ATEM_CALLS_END):]
            out.append(("call", "</tool_call>\n"))
            self.state = "after_tool"
            return True
        tag = self._tag(final)
        if tag is None:
            if final and self.buf:
                raise ProtocolError("unfinished Glimmer ATEM invoke tag")
            return False
        match = _INVOKE_RE.fullmatch(tag)
        if match is None:
            raise ProtocolError(f"expected <atem:invoke>, found {tag!r}")
        name = match.group(2)
        if not name:
            raise ProtocolError("empty Glimmer tool name")
        self.buf = self.buf[len(tag):]
        out.append(("call", f"<tool_call>\n<function={name}>\n"))
        self.state = "invoke_body"
        return True

    def _invoke_body(self, final: bool, out: list[tuple]) -> bool:
        self.buf = self.buf.lstrip()
        if self.buf.startswith(ATEM_INVOKE_END):
            self.buf = self.buf[len(ATEM_INVOKE_END):]
            out.append(("call", "</function>\n"))
            self.calls += 1
            self.state = "between_invokes"
            return True
        if self.buf.startswith(ATEM_CALLS_END):
            # Close an omitted invoke tag, then let the block closer finish the call.
            out.append(("call", "</function>\n"))
            self.calls += 1
            self.state = "between_invokes"
            return True
        tag = self._tag(final)
        if tag is None:
            if final and self.buf:
                raise ProtocolError("unfinished Glimmer ATEM parameter tag")
            return False
        match = _PARAMETER_RE.fullmatch(tag)
        if match is None:
            raise ProtocolError(f"expected <atem:parameter>, found {tag!r}")
        name = match.group(2)
        if not name:
            raise ProtocolError("empty Glimmer parameter name")
        self.buf = self.buf[len(tag):]
        self._param = name
        out.append(("call", f"<parameter={name}>\n"))
        self.state = "param_value"
        return True

    def _param_value(self, final: bool, out: list[tuple]) -> bool:
        at = self.buf.find(ATEM_PARAMETER_END)
        if at >= 0:
            value, self.buf = self.buf[:at], self.buf[at + len(ATEM_PARAMETER_END):]
            out.append(("call", value))
            out.append(("call", "\n</parameter>\n"))
            self.state = "invoke_body"
            return True
        keep = 0 if final else _hold(self.buf, (ATEM_PARAMETER_END,))
        cut = len(self.buf) - keep
        if cut:
            out.append(("call", self.buf[:cut]))
            self.buf = self.buf[cut:]
        if final and self.buf:
            raise ProtocolError(f"unclosed Glimmer parameter {self._param!r}")
        return False

    def _between_invokes(self, final: bool, out: list[tuple]) -> bool:
        self.buf = self.buf.lstrip()
        if self.buf.startswith(ATEM_CALLS_END):
            self.buf = self.buf[len(ATEM_CALLS_END):]
            out.append(("call", "</tool_call>\n"))
            self.state = "after_tool"
            return True
        if self.buf.startswith(ATEM_INVOKE):
            self.state = "invoke_start"
            return True
        if not final and (ATEM_CALLS_END.startswith(self.buf) or ATEM_INVOKE.startswith(self.buf)):
            return False
        if final and not self.buf:
            return False
        raise ProtocolError("expected another ATEM invoke or </atem:function_calls>")

    def _after_tool(self, final: bool, out: list[tuple]) -> bool:
        self.buf = self.buf.lstrip()
        if not self.buf:
            return False
        for tag in (EOM, EOT, ASSISTANT):
            if self.buf.startswith(tag):
                self.buf = self.buf[len(tag):]
                if tag == EOT:
                    self.state, self.complete = "done", True
                elif tag == EOM:
                    self.state = "between"
                else:
                    self.state, self._header_started = "header", True
                self.recipient = None
                return True
        if not final and any(tag.startswith(self.buf) for tag in (EOM, EOT, ASSISTANT, START)):
            return False
        # A trailing answer without a repeated start is accepted as content, not silently discarded.
        self.state, self.recipient = "content", USER
        return True

    def _run(self, final: bool, out: list[tuple]) -> None:
        while self.state != "done":
            before = (self.state, len(self.buf))
            if self.state == "header":
                progress = self._header(final, out)
            elif self.state in ("reasoning", "content"):
                progress = self._plain(final, out)
            elif self.state == "between":
                progress = self._between(final, out)
            elif self.state == "tool_start":
                progress = self._tool_start(final, out)
            elif self.state == "invoke_start":
                progress = self._invoke_start(final, out)
            elif self.state == "invoke_body":
                progress = self._invoke_body(final, out)
            elif self.state == "param_value":
                progress = self._param_value(final, out)
            elif self.state == "between_invokes":
                progress = self._between_invokes(final, out)
            elif self.state == "after_tool":
                progress = self._after_tool(final, out)
            else:
                raise ProtocolError(f"unknown Glimmer reader state {self.state!r}")
            if not progress and before == (self.state, len(self.buf)):
                break
            if not progress and self.state in ("header", "between", "tool_start", "invoke_start", "invoke_body",
                                               "param_value", "between_invokes", "after_tool"):
                # Some handlers consume whitespace or change state without emitting an event.
                if before == (self.state, len(self.buf)):
                    break

    def feed(self, text: str = "", *, final: bool = False) -> list[tuple]:
        if self.complete:
            return []
        self.buf += text
        out: list[tuple] = []
        self._run(final, out)
        return out

    def finish(self, reason: str | None = None) -> list[tuple]:
        """Flush plain text at a cut-off; an incomplete ATEM call remains for OutputParser.finish."""
        del reason
        if self._finished:
            return []
        self._finished = True
        out: list[tuple] = []
        self._run(True, out)
        if self.state in ("reasoning", "content") and self.buf:
            self._emit_text(self.buf, out)
            self.buf = ""
        elif self.state == "header" and self.buf:
            self._emit_text(self.buf, out)
            self.buf = ""
        return out


Reader = GlimmerDialect
GlimmerTranslator = GlimmerDialect


def server_text(events: Iterable[tuple]) -> str:
    """Render reader events as the server's Think/XML text form (mainly for diagnostics and tests)."""
    parts: list[str] = []
    thinking = False
    for event in events:
        kind, text = event[0], event[1]
        if kind == "reasoning":
            if not thinking:
                parts.append("<think>")
                thinking = True
            parts.append(text)
        else:
            if thinking:
                parts.append("</think>")
                thinking = False
            parts.append(text)
    if thinking:
        parts.append("</think>")
    return "".join(parts)


def translate(text: str, *, thinking: bool = True) -> str:
    reader = GlimmerDialect(thinking=thinking)
    return server_text(reader.feed(text) + reader.finish())
