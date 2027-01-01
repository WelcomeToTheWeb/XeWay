# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""serve/mistral5.py - XeWay: Mistral 5's reply text (NemoChonk Nano) for the server, chosen by the chat template's
call form, "mistral5" (a template that writes `[TOOL_CALLS]`, as llama.cpp's
models/templates/mistralai-NemoChonk.jinja).

The model writes its reasoning and its calls with control tokens:

    [THINK]REASONING[/THINK]ANSWER</s>
    [THINK]REASONING[/THINK][TOOL_CALLS]get_weather[ARGS]{"city": "Zagreb", "days": 3}[TOOL_CALLS]...</s>

Mistral5OutputParser parses those native control tokens and JSON arguments directly into OutputParser Event objects
(without round-tripping JSON arguments through XML `<parameter>` tags, which could truncate arguments containing
`</parameter>`/`</function>`/`</tool_call>`, coerce untyped JSON strings into numbers/booleans, or drop calls after
an unclosed code fence).
"""
from __future__ import annotations

import json
import re

from serve.frontend import (
    Event,
    ToolCall,
    _SKIP,
    _argument_value,
    _properties,
    _schema_hints,
    unwrap_arguments,
)

THINK, THINK_END = "[THINK]", "[/THINK]"
CALLS, ARGS = "[TOOL_CALLS]", "[ARGS]"
IMG, IMG_BREAK, IMG_END = "[IMG]", "[IMG_BREAK]", "[IMG_END]"
MARKERS = (THINK, THINK_END, CALLS, ARGS)
EFFORTS = ("low", "high", "max")
_NAME_MAX = 200          # a call's name longer than this is text, not a name
_ARGS_MAX = 1 << 20      # arguments that never close are text after this many characters
_TRAILING_COMMA = re.compile(r",\s*([}\]])")


def expand_image_ids(ids: list[int], encoded: list, img_id: int, img_end_id: int) -> list[int]:
    """Expand each template-emitted `[IMG]` token into `n_rows` `[IMG]` placeholders followed by `[IMG_END]`.

    Matches Pixtral / Mistral 5 (`llama.cpp` `mtmd.cpp:1210-1213, 2243-2244`): the SVE1 block already carries internal
    `v.token_embd.img_break` rows after each merged grid row except the last, and `[IMG_END]` closes the image.
    Literal `[IMG]` strings inside user/tool text are escaped before Jinja rendering via `VISION_TAGS` so they never
    appear as `img_id`.
    """
    out: list[int] = []
    k = 0
    for t in ids:
        if t == img_id:
            if k == len(encoded):
                raise ValueError("the prompt and its images do not match")
            n_rows = int(encoded[k][1])
            if n_rows < 1:
                raise ValueError("encoded image has no rows")
            out.extend([img_id] * n_rows)
            out.append(img_end_id)
            k += 1
        else:
            out.append(t)
    if k != len(encoded):
        raise ValueError("the prompt and its images do not match")
    return out


def effort(value) -> str:
    """A request's reasoning effort -> the template's (low, high or max: it refuses any other)."""
    return {"none": "low", "off": "low", "minimal": "low", "low": "low", "medium": "high", "high": "high",
            "xhigh": "max", "max": "max"}.get(str(value).lower() if value is not None else "", "high")


def _json_end(s: str, openers: str = "{") -> int:
    """The end of the JSON object (or array when openers includes '[') at the start of s after whitespace,
    -1 while it has not closed, or -2 if the first non-whitespace character is not an expected opener."""
    i = len(s) - len(s.lstrip())
    if i >= len(s):
        return -1
    if s[i] not in openers:
        return -2
    depth, in_str, esc = 0, False, False
    for j in range(i, len(s)):
        c = s[j]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c in "{[":
            depth += 1
        elif c in "}]":
            depth -= 1
            if depth == 0:
                return j + 1
    return -1


def _parse_json_lenient(raw: str, recover: bool = False):
    """Parse a JSON object/array, applying lightweight recovery (trailing commas) when recover=True."""
    try:
        return json.loads(raw)
    except ValueError:
        if not recover:
            return None
    cleaned = _TRAILING_COMMA.sub(r"\1", raw)
    try:
        return json.loads(cleaned)
    except ValueError:
        return None


def _normalize_args(args: dict, schema: dict | None, notes: list[str] | None, recover: bool) -> dict:
    """Normalize a JSON-parsed argument dict against a tool's schema without corrupting JSON string types.

    Unlike XML parameter parsing, Mistral 5 already emits typed JSON values, so strings stay strings unless the
    declared schema explicitly forbids "string" (e.g. model wrote `"30"` for an integer parameter).
    """
    props = _properties(schema)
    root = schema.get("parameters") if isinstance(schema, dict) else None
    if recover and unwrap_arguments(args, props):
        args = args["arguments"]
    if not props:
        return dict(args)
    out: dict = {}
    for k, v in args.items():
        declared = props.get(k)
        if declared is None:
            out[k] = v
            continue
        types, _ = _schema_hints(declared, root)
        if v is None:
            if types is not None and "null" not in types:
                continue   # omit non-nullable null placeholder, matching frontend._argument_value
            out[k] = None
        elif isinstance(v, str) and types is not None and "string" not in types:
            coerced = _argument_value(v, declared, root, notes)
            if coerced is not _SKIP:
                out[k] = coerced
        else:
            out[k] = v
    return out


def qwen_call(name: str, args: dict) -> str:
    """A call in the form OutputParser reads (kept for compatibility with callers/tests)."""
    out = [f"<tool_call>\n<function={name}>\n"]
    for k, v in args.items():
        val = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
        out.append(f"<parameter={k}>\n{val}\n</parameter>\n")
    out.append("</function>\n</tool_call>\n")
    return "".join(out)


class Mistral5Translator:
    """Mistral 5's reply text -> the server's Qwen-XML form, a delta at a time (legacy helper)."""

    def __init__(self):
        self.buf = ""
        self.state = "text"     # text | name (after [TOOL_CALLS]) | args (after [ARGS])
        self.name = ""
        self.start = True       # the reply's start: the parser is in its reasoning until the model says otherwise

    @property
    def held(self) -> str:
        return self.buf

    def feed(self, delta: str) -> str:
        self.buf += delta
        return self._run(final=False)

    def flush(self) -> str:
        return self._run(final=True)

    def _run(self, final: bool) -> str:
        out: list[str] = []
        if self.start and self.buf:
            if not final and len(self.buf) < len(THINK) and THINK.startswith(self.buf):
                return ""
            self.start = False
            if self.buf.startswith(THINK):
                self.buf = self.buf[len(THINK):]
            else:
                out.append("</think>")
        while self.buf:
            if self.state == "text":
                at = self.buf.find("[")
                if at < 0:
                    out.append(self.buf)
                    self.buf = ""
                    break
                if at:
                    out.append(self.buf[:at])
                    self.buf = self.buf[at:]
                hit = next((m for m in MARKERS if self.buf.startswith(m)), None)
                if hit is None:
                    if not final and any(m.startswith(self.buf) for m in MARKERS):
                        break
                    out.append("[")
                    self.buf = self.buf[1:]
                    continue
                self.buf = self.buf[len(hit):]
                if hit == THINK:
                    pass
                elif hit == THINK_END:
                    out.append("</think>")
                elif hit == CALLS:
                    self.state, self.name = "name", ""
                else:
                    out.append(hit)
            elif self.state == "name":
                at = self.buf.find(ARGS)
                if at < 0:
                    if len(self.buf) > _NAME_MAX or final:
                        out.append(CALLS + self.buf)
                        self.buf, self.state = "", "text"
                    break
                self.name = self.buf[:at].strip()
                self.buf = self.buf[at + len(ARGS):]
                self.state = "args"
            else:
                end = _json_end(self.buf)
                if end == -1 and not final and len(self.buf) <= _ARGS_MAX:
                    break
                args = _parse_json_lenient(self.buf[:end], recover=True) if end > 0 else None
                if not isinstance(args, dict):
                    nxt = self.buf.find(CALLS)
                    if nxt >= 0:
                        out.append(CALLS + self.name + ARGS + self.buf[:nxt])
                        self.buf, self.state = self.buf[nxt:], "text"
                        continue
                    out.append(CALLS + self.name + ARGS + self.buf)
                    self.buf, self.state = "", "text"
                    break
                out.append(qwen_call(self.name, args))
                self.buf, self.state = self.buf[end:], "text"
        return "".join(out)


class Mistral5OutputParser:
    """Direct streaming parser for Mistral 5's native control tokens and JSON tool calls.

    Implements OutputParser's interface (feed, finish, state, buf, pending, clean, wrap_up, wrap_up_short,
    think_open, rescued, refused, unread, unread_names, notes, stray_think) without XML round-tripping.
    """

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = False,
                 recover: bool = False, declared_only: bool = False, deferred: bool = False, **_):
        self.schemas = {t["name"]: t for t in tools or [] if isinstance(t, dict) and t.get("name")}
        aliases: dict[str, set[str]] = {}
        for name in self.schemas:
            for prefix in ("tools.", "functions.", "default_api."):
                aliases.setdefault(prefix + name, set()).add(name)
            if "." in name:
                aliases.setdefault(name.rsplit(".", 1)[-1], set()).add(name)
        self.aliases = {alias: next(iter(names)) for alias, names in aliases.items()
                        if len(names) == 1 and alias not in self.schemas}
        self.stream_tools = stream_tools
        self.recover = recover
        self.declared_only = declared_only
        self.deferred = deferred
        self.thinking = True            # Mistral 5 opens its own thinking with [THINK]
        self.state = "reasoning"        # "reasoning" | "rcall" | "content" | "call"
        self.buf = ""
        self.pending: list[list] = []
        self.rescued = 0
        self.refused = 0
        self.unread = 0
        self.unread_names: list[str] = []
        self.notes: list[str] = []
        self.stray_think = 0
        self.think_end_glued = False
        # server.py thinking-budget wrap-up and reopen ban in Mistral 5's control tokens
        self.wrap_up = "\n\nI have thought about this long enough; time to give my answer.\n" + THINK_END
        self.wrap_up_short = THINK_END
        self.think_open = THINK
        # internal state
        self._start = True
        self._lead = False
        self._call_phase = ""           # "name" | "args" | "name_think" | "json_array"
        self._call_name = ""
        self._call_raw = ""
        self._in_rcall = False

    @property
    def clean(self) -> bool:
        return not self.buf and not self.pending and self.state not in ("call", "rcall")

    def _resolve_name(self, raw: str) -> str:
        name = raw.strip()
        if not name:
            return ""
        if name in self.schemas:
            return name
        if name in self.aliases:
            return self.aliases[name]
        # Strip spaced prefixes like "tools get_weather" / "functions get_weather"
        for prefix in ("tools ", "functions ", "default_api "):
            if name.startswith(prefix):
                cand = name[len(prefix):].strip()
                if cand in self.schemas:
                    return cand
                if cand in self.aliases:
                    return self.aliases[cand]
        return name

    def _callable(self, name: str) -> bool:
        if not name:
            return False
        if not self.schemas:
            return not self.declared_only
        return name in self.schemas or name in self.aliases or self.deferred

    def _emit_call(self, name: str, args: dict) -> list[Event]:
        resolved = self._resolve_name(name)
        norm = _normalize_args(args, self.schemas.get(resolved), self.notes, self.recover)
        call = ToolCall(name=resolved, arguments=norm)
        if self.stream_tools:
            return [
                Event("tool_start", call=call),
                Event("tool_args", json.dumps(call.arguments, ensure_ascii=False), call=call),
                Event("tool_call", call=call),
            ]
        return [Event("tool_call", call=call)]

    def _emit_or_reject(self, name: str, args: dict, raw: str, in_reasoning: bool) -> list[Event]:
        resolved = self._resolve_name(name)
        if self._callable(resolved):
            norm = _normalize_args(args, self.schemas.get(resolved), self.notes, self.recover)
            call = ToolCall(name=resolved, arguments=norm)
            if in_reasoning:
                self.pending.append([raw, call])
                return []
            if self.stream_tools:
                return [
                    Event("tool_start", call=call),
                    Event("tool_args", json.dumps(call.arguments, ensure_ascii=False), call=call),
                    Event("tool_call", call=call),
                ]
            return [Event("tool_call", call=call)]
        self.unread += 1
        if resolved and len(self.unread_names) < 8 and resolved not in self.unread_names:
            self.unread_names.append(resolved)
        if in_reasoning:
            out = self._release_pending(False)
            out.append(Event("reasoning", raw))
            return out
        return [Event("content", raw)]

    def _release_pending(self, as_calls: bool) -> list[Event]:
        if not self.pending:
            return []
        items, self.pending = self.pending, []
        out: list[Event] = []
        for raw, call in items:
            if as_calls and call is not None:
                self.rescued += 1
                if self.stream_tools:
                    out.append(Event("tool_start", call=call))
                    out.append(Event("tool_args", json.dumps(call.arguments, ensure_ascii=False), call=call))
                out.append(Event("tool_call", call=call))
            else:
                if call is not None:
                    self.refused += 1
                out.append(Event("reasoning", raw))
        return out

    def _start_call(self, in_reasoning: bool) -> None:
        self._in_rcall = in_reasoning
        self.state = "rcall" if in_reasoning else "call"
        self._call_phase = "name"
        self._call_name = ""
        self._call_raw = CALLS

    def _exit_call(self) -> None:
        self.state = "reasoning" if self._in_rcall else "content"
        self._call_phase = ""
        self._call_name = ""
        self._call_raw = ""
        if not self._in_rcall:
            self._lead = True
        self._in_rcall = False

    def _abort_call(self, text: str) -> list[Event]:
        in_r = self._in_rcall
        self._exit_call()
        if in_r:
            out = self._release_pending(False)
            if text:
                out.append(Event("reasoning", text))
            return out
        return [Event("content", text)] if text else []

    def _is_marker_prefix(self, s: str) -> bool:
        return bool(s) and any(m.startswith(s) for m in MARKERS)

    def feed(self, delta: str) -> list[Event]:
        if not delta:
            return []
        self.buf += delta
        return self._run(final=False)

    def finish(self, reason: str | None = None) -> list[Event]:
        out = self._run(final=True)
        if self.pending:
            out += self._release_pending(reason != "length")
        return out

    def _run(self, final: bool) -> list[Event]:
        out: list[Event] = []
        if self._start and self.buf:
            if not final and len(self.buf) < len(THINK) and THINK.startswith(self.buf):
                return out
            self._start = False
            if self.buf.startswith(THINK):
                self.buf = self.buf[len(THINK):]
                self.state = "reasoning"
            else:
                self.state = "content"
                self._lead = True
        while self.buf:
            if self.state == "reasoning":
                if self.pending:
                    stripped = self.buf.lstrip()
                    if len(stripped) < len(self.buf):
                        self.pending[-1][0] += self.buf[:len(self.buf) - len(stripped)]
                        self.buf = stripped
                    if not self.buf:
                        break
                    if self.buf.startswith(CALLS):
                        self.buf = self.buf[len(CALLS):]
                        self._start_call(in_reasoning=True)
                        continue
                    if self.buf.startswith(THINK_END):
                        self.buf = self.buf[len(THINK_END):]
                        out += self._release_pending(True)
                        self.state, self._lead = "content", True
                        continue
                    if not final and (CALLS.startswith(self.buf) or THINK_END.startswith(self.buf)):
                        break
                    out += self._release_pending(False)
                    continue
                at = self.buf.find("[")
                if at < 0:
                    out.append(Event("reasoning", self.buf))
                    self.buf = ""
                    break
                if at:
                    out.append(Event("reasoning", self.buf[:at]))
                    self.buf = self.buf[at:]
                hit = next((m for m in MARKERS if self.buf.startswith(m)), None)
                if hit is None:
                    if not final and self._is_marker_prefix(self.buf):
                        break
                    out.append(Event("reasoning", "["))
                    self.buf = self.buf[1:]
                    continue
                self.buf = self.buf[len(hit):]
                if hit == THINK_END:
                    self.state, self._lead = "content", True
                elif hit == CALLS:
                    if self.schemas or not self.declared_only:
                        self._start_call(in_reasoning=True)
                    else:
                        out.append(Event("reasoning", hit))
                elif hit == THINK:
                    pass
                else:
                    out.append(Event("reasoning", hit))
            elif self.state == "content":
                if self._lead:
                    stripped = self.buf.lstrip("\n")
                    if not stripped:
                        self.buf = ""
                        break
                    self.buf, self._lead = stripped, False
                at = self.buf.find("[")
                if at < 0:
                    out.append(Event("content", self.buf))
                    self.buf = ""
                    break
                if at:
                    out.append(Event("content", self.buf[:at]))
                    self.buf = self.buf[at:]
                hit = next((m for m in MARKERS if self.buf.startswith(m)), None)
                if hit is None:
                    if not final and self._is_marker_prefix(self.buf):
                        break
                    out.append(Event("content", "["))
                    self.buf = self.buf[1:]
                    continue
                self.buf = self.buf[len(hit):]
                if hit == CALLS:
                    self._start_call(in_reasoning=False)
                elif hit == THINK_END:
                    self.stray_think += 1
                elif hit == THINK:
                    self.state = "reasoning"
                else:
                    out.append(Event("content", hit))
            else:
                # self.state in ("call", "rcall")
                if not self._step_call(out, final):
                    break
        if final and self.state in ("call", "rcall"):
            self._step_call(out, final=True)
        return out

    def _step_call(self, out: list[Event], final: bool) -> bool:
        """Advance call parsing by one step. Returns True to keep looping, False to wait for more input."""
        if self._call_phase == "name_think":
            end = self.buf.find(THINK_END)
            if end >= 0:
                thought = self.buf[:end]
                if thought:
                    out.append(Event("reasoning", thought))
                self.buf = self.buf[end + len(THINK_END):]
                self._call_phase = "name"
                return True
            if final:
                if self.buf:
                    out.append(Event("reasoning", self.buf))
                    self.buf = ""
                out += self._abort_call("")
                return False
            # Emit safe prefix while holding possible partial [/THINK]
            keep = 0
            for k in range(min(len(THINK_END) - 1, len(self.buf)), 0, -1):
                if THINK_END.startswith(self.buf[-k:]):
                    keep = k
                    break
            if len(self.buf) > keep:
                out.append(Event("reasoning", self.buf[:len(self.buf) - keep]))
                self.buf = self.buf[len(self.buf) - keep:]
            return False

        if self._call_phase == "json_array":
            end = _json_end(self.buf, openers="[")
            if end == -1 and not final and len(self.buf) <= _ARGS_MAX:
                return False
            parsed = _parse_json_lenient(self.buf[:end], recover=self.recover) if end > 0 else None
            if isinstance(parsed, list) and parsed and all(isinstance(x, dict) and x.get("name") for x in parsed):
                in_r = self._in_rcall
                raw = self._call_raw + self.buf[:end]
                self.buf = self.buf[end:]
                self._exit_call()
                for item in parsed:
                    iname = str(item.get("name") or "")
                    iargs = item.get("arguments")
                    if isinstance(iargs, str):
                        iargs = _parse_json_lenient(iargs, recover=True)
                    if not isinstance(iargs, dict):
                        iargs = {}
                    out += self._emit_or_reject(iname, iargs, raw, in_r)
                return True
            nxt = self.buf.find(CALLS)
            if nxt >= 0:
                chunk, self.buf = self.buf[:nxt], self.buf[nxt:]
                out += self._abort_call(self._call_raw + chunk)
                return True
            chunk, self.buf = self.buf, ""
            out += self._abort_call(self._call_raw + chunk)
            return False

        if self._call_phase == "name":
            # Handle brief [THINK]...[/THINK] emitted right after [TOOL_CALLS] (before the tool name)
            lead = self.buf.lstrip()
            if lead.startswith(THINK):
                self.buf = lead[len(THINK):]
                self._call_phase = "name_think"
                return True
            if not final and lead and THINK.startswith(lead):
                return False
            # Handle Mistral-v3 JSON array calls: [TOOL_CALLS][{"name": "...", "arguments": {...}}]
            if lead.startswith("[") and not any(lead.startswith(m) for m in MARKERS):
                if not final and self._is_marker_prefix(lead):
                    return False
                if len(lead) >= 2 and (lead[1] == "{" or lead[1].isspace()):
                    self.buf = lead
                    self._call_phase = "json_array"
                    return True
                if not final and lead == "[":
                    return False

            # Check for [/THINK] closing reasoning mid-name in rcall
            if self._in_rcall:
                te = self.buf.find(THINK_END)
                ar = self.buf.find(ARGS)
                if te >= 0 and (ar < 0 or te < ar):
                    cand = self._resolve_name(self.buf[:te])
                    if self._callable(cand):
                        raw = self._call_raw + self.buf[:te]
                        self.buf = self.buf[te:]
                        self._exit_call()
                        out += self._emit_or_reject(cand, {}, raw, True)
                        return True
                    chunk, self.buf = self.buf[:te], self.buf[te:]
                    out += self._abort_call(self._call_raw + chunk)
                    return True

            at_args = self.buf.find(ARGS)
            at_calls = self.buf.find(CALLS)
            at_brace = self.buf.find("{")

            # Missing [ARGS] before JSON object: [TOOL_CALLS]name{"k": "v"}
            if at_brace >= 0 and (at_args < 0 or at_brace < at_args) and (at_calls < 0 or at_brace < at_calls):
                cand = self._resolve_name(self.buf[:at_brace])
                if cand and self._callable(cand):
                    self._call_name = cand
                    self._call_raw += self.buf[:at_brace]
                    self.buf = self.buf[at_brace:]
                    self._call_phase = "args"
                    return True

            # 0-arg call followed immediately by another [TOOL_CALLS]
            if at_calls >= 0 and (at_args < 0 or at_calls < at_args):
                cand = self._resolve_name(self.buf[:at_calls])
                if cand and self._callable(cand):
                    in_r = self._in_rcall
                    raw = self._call_raw + self.buf[:at_calls]
                    self.buf = self.buf[at_calls:]
                    self._exit_call()
                    out += self._emit_or_reject(cand, {}, raw, in_r)
                    return True
                chunk, self.buf = self.buf[:at_calls], self.buf[at_calls:]
                out += self._abort_call(self._call_raw + chunk)
                return True

            if at_args >= 0:
                self._call_name = self.buf[:at_args].strip()
                self._call_raw += self.buf[:at_args + len(ARGS)]
                self.buf = self.buf[at_args + len(ARGS):]
                self._call_phase = "args"
                return True

            if final:
                cand = self._resolve_name(self.buf)
                if cand and self._callable(cand):
                    in_r = self._in_rcall
                    raw = self._call_raw + self.buf
                    self.buf = ""
                    self._exit_call()
                    out += self._emit_or_reject(cand, {}, raw, in_r)
                    return False
                chunk, self.buf = self.buf, ""
                out += self._abort_call(self._call_raw + chunk)
                return False

            if len(self.buf) > _NAME_MAX:
                chunk, self.buf = self.buf, ""
                out += self._abort_call(self._call_raw + chunk)
                return False
            return False

        # self._call_phase == "args"
        lead = self.buf.lstrip()
        # Empty [ARGS] immediately followed by next [TOOL_CALLS] or [/THINK] or EOF
        if not lead:
            if not final:
                return False
            in_r = self._in_rcall
            raw = self._call_raw + self.buf
            name = self._call_name
            self.buf = ""
            self._exit_call()
            if self._callable(self._resolve_name(name)):
                out += self._emit_or_reject(name, {}, raw, in_r)
            else:
                out += [Event("reasoning" if in_r else "content", raw)]
            return False

        if lead.startswith(CALLS) or (self._in_rcall and lead.startswith(THINK_END)):
            ws = len(self.buf) - len(lead)
            in_r = self._in_rcall
            raw = self._call_raw + self.buf[:ws]
            name = self._call_name
            self.buf = lead
            self._exit_call()
            if self._callable(self._resolve_name(name)):
                out += self._emit_or_reject(name, {}, raw, in_r)
            else:
                out += [Event("reasoning" if in_r else "content", raw)]
            return True

        if not final and self._is_marker_prefix(lead):
            return False

        end = _json_end(self.buf, openers="{")
        if end == -1 and not final and len(self.buf) <= _ARGS_MAX:
            return False
        args = _parse_json_lenient(self.buf[:end], recover=self.recover) if end > 0 else None
        if isinstance(args, dict):
            in_r = self._in_rcall
            raw = self._call_raw + self.buf[:end]
            name = self._call_name
            self.buf = self.buf[end:]
            self._exit_call()
            out += self._emit_or_reject(name, args, raw, in_r)
            return True

        # Unparseable arguments: recover cleanly up to the next [TOOL_CALLS] so later calls are preserved
        nxt = self.buf.find(CALLS)
        if nxt >= 0:
            chunk, self.buf = self.buf[:nxt], self.buf[nxt:]
            out += self._abort_call(self._call_raw + chunk)
            return True
        chunk, self.buf = self.buf, ""
        out += self._abort_call(self._call_raw + chunk)
        return False


def to_mistral5_force(force: str | None) -> str | None:
    """forced_call's opening of a call in the Qwen form -> the same opening in Mistral 5's spelling."""
    if not force:
        return force
    marker = "<function="
    at = force.find(marker)
    if at < 0:
        return CALLS
    name = force[at + len(marker):]
    return CALLS + (name[:-2] + ARGS if name.endswith(">\n") else name)
