# SPDX-FileCopyrightText: 2026 the XeWay contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Unit tests for serve/mistral5.py (Mistral 5 / NemoChonk native control-token & tool-call parser)."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[1]
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))

from serve import mistral5  # noqa: E402
from serve.mistral5 import Mistral5OutputParser  # noqa: E402

TOOLS = [
    {
        "name": "write",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "shell",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "timeout": {"type": "integer"},
                "extra": {},
            },
            "required": ["command"],
        },
    },
    {
        "name": "get_weather",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "days": {"type": "integer"},
            },
            "required": ["city"],
        },
    },
    {
        "name": "ping",
        "parameters": {"type": "object", "properties": {}},
    },
]


def parse_all(text: str, *, step: int = 0, **kwargs):
    p = Mistral5OutputParser(tools=TOOLS, **kwargs)
    evs = []
    if step <= 0:
        evs += p.feed(text)
    else:
        for i in range(0, len(text), step):
            evs += p.feed(text[i:i + step])
    evs += p.finish("stop")
    return p, evs


def calls_of(evs):
    return [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"]


class Mistral5ParserTest(unittest.TestCase):
    def check_steps(self, text: str, want_calls, *, want_reasoning=None, want_content=None, **kwargs):
        for step in (0, 1, 3, 7):
            with self.subTest(step=step):
                p, evs = parse_all(text, step=step, **kwargs)
                self.assertEqual(calls_of(evs), want_calls)
                if want_reasoning is not None:
                    got_r = "".join(e.text for e in evs if e.kind == "reasoning")
                    self.assertEqual(got_r, want_reasoning)
                if want_content is not None:
                    got_c = "".join(e.text for e in evs if e.kind == "content")
                    self.assertEqual(got_c, want_content)
                self.assertTrue(p.clean)

    def test_standard_thinking_and_parallel_calls(self):
        text = (
            '[THINK]Let me check both cities.[/THINK]'
            '[TOOL_CALLS]get_weather[ARGS]{"city": "Zagreb", "days": 3}'
            '[TOOL_CALLS]get_weather[ARGS]{"city": "Tokyo", "days": 1}'
        )
        self.check_steps(
            text,
            [("get_weather", {"city": "Zagreb", "days": 3}), ("get_weather", {"city": "Tokyo", "days": 1})],
            want_reasoning="Let me check both cities.",
            want_content="",
            stream_tools=True,
            recover=True,
        )

    def test_xml_tags_inside_string_arguments_are_not_corrupted(self):
        tricky = (
            "line 1\n<tool_call>\n<function=evil>\n<parameter=x>\n"
            "inner\n</parameter>\n</function>\n</tool_call>\nline 2"
        )
        payload = json.dumps({"path": "test.xml", "content": tricky})
        text = f"[THINK]writing file[/THINK][TOOL_CALLS]write[ARGS]{payload}"
        self.check_steps(
            text,
            [("write", {"path": "test.xml", "content": tricky})],
            want_reasoning="writing file",
            want_content="",
            stream_tools=True,
            recover=True,
        )

    def test_json_string_types_preserved_and_schema_coercion_safe(self):
        # "extra" has empty schema {} (untyped): JSON strings like "true"/"123"/"{}" MUST stay strings!
        # "timeout" is declared integer: "30" coerces to 30, and null is dropped when not nullable.
        text1 = '[TOOL_CALLS]shell[ARGS]{"command": "echo 1", "timeout": "30", "extra": "true"}'
        self.check_steps(
            text1,
            [("shell", {"command": "echo 1", "timeout": 30, "extra": "true"})],
            recover=True,
        )
        text2 = '[TOOL_CALLS]shell[ARGS]{"command": "echo 2", "timeout": null, "extra": "123"}'
        self.check_steps(
            text2,
            [("shell", {"command": "echo 2", "extra": "123"})],
            recover=True,
        )

    def test_unclosed_code_fence_or_backtick_does_not_block_tool_call(self):
        text = '[THINK]ok[/THINK]Here is a snippet with `unclosed backtick and ```\n[TOOL_CALLS]ping[ARGS]{}'
        self.check_steps(
            text,
            [("ping", {})],
            want_reasoning="ok",
            want_content="Here is a snippet with `unclosed backtick and ```\n",
            recover=True,
        )

    def test_think_block_emitted_after_tool_calls_token(self):
        # Reproduced in NEMOCHONK_NATIVE_PACK.md (17/40 tool calls emitted brief [THINK]...[/THINK] after [TOOL_CALLS])
        text = '[TOOL_CALLS][THINK]Check weather first.[/THINK]get_weather[ARGS]{"city": "Paris"}'
        self.check_steps(
            text,
            [("get_weather", {"city": "Paris"})],
            want_reasoning="Check weather first.",
            want_content="",
            recover=True,
        )

    def test_tool_call_inside_thinking_rescued_or_refused(self):
        # Rescued when followed by [/THINK] or EOF
        rescued_text = '[THINK]I should ping.\n[TOOL_CALLS]ping[ARGS]{}[/THINK]'
        for step in (0, 1, 5):
            p, evs = parse_all(rescued_text, step=step, recover=True)
            self.assertEqual(calls_of(evs), [("ping", {})])
            self.assertEqual(p.rescued, 1)
            self.assertEqual(p.refused, 0)
        # Kept as reasoning when followed by more reasoning prose
        quoted_text = '[THINK]Example: [TOOL_CALLS]ping[ARGS]{} is how to call ping.[/THINK]Done.'
        for step in (0, 1, 5):
            p, evs = parse_all(quoted_text, step=step, recover=True)
            self.assertEqual(calls_of(evs), [])
            self.assertEqual(p.rescued, 0)
            self.assertEqual(p.refused, 1)
            self.assertEqual("".join(e.text for e in evs if e.kind == "content"), "Done.")

    def test_zero_arg_and_missing_args_and_mistral_v3_array(self):
        # 0-arg without [ARGS]
        self.check_steps('[TOOL_CALLS]ping', [("ping", {})], recover=True)
        # 0-arg with empty [ARGS] followed by another call
        self.check_steps(
            '[TOOL_CALLS]ping[ARGS][TOOL_CALLS]get_weather[ARGS]{"city": "Rome"}',
            [("ping", {}), ("get_weather", {"city": "Rome"})],
            recover=True,
        )
        # Missing [ARGS] before JSON object
        self.check_steps(
            '[TOOL_CALLS]get_weather{"city": "Berlin"}',
            [("get_weather", {"city": "Berlin"})],
            recover=True,
        )
        # Mistral v3 JSON array format
        self.check_steps(
            '[TOOL_CALLS][{"name": "get_weather", "arguments": {"city": "Oslo"}}]',
            [("get_weather", {"city": "Oslo"})],
            recover=True,
        )

    def test_bad_call_does_not_drop_subsequent_valid_call(self):
        text = '[TOOL_CALLS]get_weather[ARGS]not-json[TOOL_CALLS]ping[ARGS]{}'
        self.check_steps(
            text,
            [("ping", {})],
            want_content='[TOOL_CALLS]get_weather[ARGS]not-json',
            recover=True,
        )

    def test_trailing_comma_and_prefix_alias_and_streaming_events(self):
        text = '[TOOL_CALLS]tools.get_weather[ARGS]{"city": "Lima", "days": 2,}'
        p, evs = parse_all(text, step=2, stream_tools=True, recover=True)
        self.assertEqual(calls_of(evs), [("get_weather", {"city": "Lima", "days": 2})])
        starts = [e for e in evs if e.kind == "tool_start"]
        args_evs = [e for e in evs if e.kind == "tool_args"]
        finals = [e for e in evs if e.kind == "tool_call"]
        self.assertEqual((len(starts), len(args_evs), len(finals)), (1, 1, 1))
        self.assertEqual(starts[0].call.id, finals[0].call.id)
        self.assertEqual(json.loads(args_evs[0].text), {"city": "Lima", "days": 2})

    def test_undeclared_tool_rejected_when_declared_only(self):
        text = '[TOOL_CALLS]unknown_tool[ARGS]{"a": 1}'
        p, evs = parse_all(text, declared_only=True, recover=True)
        self.assertEqual(calls_of(evs), [])
        self.assertEqual(p.unread, 1)
        self.assertEqual(p.unread_names, ["unknown_tool"])

    def test_forced_call_prefix_works(self):
        force = mistral5.to_mistral5_force("<tool_call>\n<function=get_weather>\n")
        self.assertEqual(force, "[TOOL_CALLS]get_weather[ARGS]")
        p = Mistral5OutputParser(tools=TOOLS, stream_tools=True, recover=True)
        evs = p.feed(force) + p.feed('{"city": "Vienna"}') + p.finish("stop")
        self.assertEqual(calls_of(evs), [("get_weather", {"city": "Vienna"})])


if __name__ == "__main__":
    unittest.main()
