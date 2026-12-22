# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""serve/mistral5.py - XeWay: Mistral 5's reply text (NemoChonk Nano) for the server, chosen by the chat template's
call form, "mistral5" (a template that writes `[TOOL_CALLS]`, as llama.cpp's
models/templates/mistralai-NemoChonk.jinja).

The model writes its reasoning and its calls with control tokens:

    [THINK]REASONING[/THINK]ANSWER</s>
    [THINK]REASONING[/THINK][TOOL_CALLS]get_weather[ARGS]{"city": "Zagreb", "days": 3}[TOOL_CALLS]...</s>

(a call's arguments one JSON object, the calls one after another).  The server's OutputParser (serve/frontend.py)
reads `<think>...</think>` and the Qwen form `<tool_call>\\n<function=NAME>\\n<parameter=K>\\nV\\n</parameter>\\n
</function>\\n</tool_call>`, with its streaming, its tool_choice and its recovery rules, so Mistral5Translator rewrites
the reply into that form as it streams (a call once its JSON object closes: a parameter's value is the object's, a
string as it is and anything else its JSON) and Mistral5OutputParser is the OutputParser behind it, as serve/dsml.py
does for DeepSeek-V4.1.
"""
from __future__ import annotations

import json

from serve.frontend import OutputParser

THINK, THINK_END = "[THINK]", "[/THINK]"
CALLS, ARGS = "[TOOL_CALLS]", "[ARGS]"
IMG, IMG_BREAK, IMG_END = "[IMG]", "[IMG_BREAK]", "[IMG_END]"
MARKERS = (THINK, THINK_END, CALLS, ARGS)
EFFORTS = ("low", "high", "max")
_NAME_MAX = 200          # a call's name longer than this is text, not a name
_ARGS_MAX = 1 << 20      # arguments that never close are text after this many characters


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


def _json_end(s: str) -> int:
    """The end of the JSON object at the start of s (after white space), or -1 while it has not closed."""
    i = len(s) - len(s.lstrip())
    if i >= len(s) or s[i] != "{":
        return -2 if s.strip() else -1     # -2: not an object at all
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


def qwen_call(name: str, args: dict) -> str:
    """A call in the form OutputParser reads."""
    out = [f"<tool_call>\n<function={name}>\n"]
    for k, v in args.items():
        val = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
        out.append(f"<parameter={k}>\n{val}\n</parameter>\n")
    out.append("</function>\n</tool_call>\n")
    return "".join(out)


class Mistral5Translator:
    """Mistral 5's reply text -> the server's form, a delta at a time; only a marker still arriving, a call's name
    and its unclosed arguments are held back."""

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
            # the model opens its own thinking: a reply that starts with [THINK] goes on in the parser's reasoning,
            # any other closes that reasoning at once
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
                        break                                   # a marker still arriving
                    out.append("[")
                    self.buf = self.buf[1:]
                    continue
                self.buf = self.buf[len(hit):]
                if hit == THINK:                                # a second thinking: its text as text
                    pass
                elif hit == THINK_END:
                    out.append("</think>")
                elif hit == CALLS:
                    self.state, self.name = "name", ""
                else:                                           # a stray [ARGS]: text
                    out.append(hit)
            elif self.state == "name":
                at = self.buf.find(ARGS)
                if at < 0:
                    if len(self.buf) > _NAME_MAX or final:      # never an [ARGS]: the text it was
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
                try:
                    args = json.loads(self.buf[:end]) if end > 0 else None
                except ValueError:
                    args = None
                if not isinstance(args, dict):                  # not a call's arguments: the text it was
                    out.append(CALLS + self.name + ARGS + self.buf)
                    self.buf, self.state = "", "text"
                    break
                out.append(qwen_call(self.name, args))
                self.buf, self.state = self.buf[end:], "text"
        return "".join(out)


class Mistral5OutputParser(OutputParser):
    """OutputParser for Mistral 5: its control-token reasoning and calls read as the template-form ones they are."""

    def __init__(self, *args, **kwargs):
        kwargs["thinking"] = True       # the model, not the prompt, opens its thinking (Mistral5Translator.start)
        super().__init__(*args, **kwargs)
        self.m5 = Mistral5Translator()
        # the server's thinking-budget wrap-up and the reopen ban, in the model's own control tokens
        self.wrap_up = "\n\nI have thought about this long enough; time to give my answer.\n" + THINK_END
        self.wrap_up_short = THINK_END
        self.think_open = THINK

    def feed(self, delta: str):
        return super().feed(self.m5.feed(delta))

    def finish(self, reason: str | None = None):
        rest = self.m5.flush()
        out = super().feed(rest) if rest else []
        return out + super().finish(reason)

    @property
    def clean(self) -> bool:
        return not getattr(self, "buf", "") and not self.m5.held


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
