# SPDX-FileCopyrightText: 2026 the XeWay contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""Host-only tests for Muse Glimmer's template, media markers, and ATEM stream reader.

    python -m unittest serve.test_glimmer_dialect -v

No model weights, GPU, or network are used.  ATEM validity here is parser validity only; these tests do not claim a
constrained grammar for Glimmer tool calls.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import random
import struct
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve import frontend as frontend_api  # noqa: E402
from serve import glimmer_dialect as G  # noqa: E402
from serve import glimmer_kind  # noqa: E402
from serve.frontend import ChatTemplate, OutputParser, forced_call, literal_tags  # noqa: E402
from serve.server import (  # noqa: E402
    ByteTokenizer, MockEngine, Service, active_stop_token_ids, aligned_completion_lps, stop_token_ids)
from serve.structured import call_names_grammar, tool_grammar  # noqa: E402

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "fixtures" / "glimmer" / "chat_template.jinja"
UPSTREAM = HERE / "fixtures" / "glimmer" / "upstream_chat_template.jinja"
TOOLS = [
    {"name": "one", "description": "first", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}}},
    {"name": "two", "description": "second", "parameters": {"type": "object", "properties": {"y": {"type": "string"}}}},
]


def atem(name: str, parameters=(), *, end: str = G.EOT) -> str:
    """One native assistant tool message, after the generation prompt's `<|start|>assistant`."""
    out = f' to={name}{G.MESSAGE}{G.ATEM_CALLS}\n<atem:invoke name="{name}">\n'
    for key, value in parameters:
        out += f'<atem:parameter name="{key}">{value}</atem:parameter>\n'
    return out + f'</atem:invoke>\n{G.ATEM_CALLS_END}{end}'


REASONING_FINAL = (f' to=self{G.MESSAGE}think{G.EOM}' + G.ASSISTANT +
                   f' to=user{G.MESSAGE}answer{G.EOT}')
ANSWER_CALL = (f' to=user{G.MESSAGE}answer{G.EOM}' + G.ASSISTANT +
               atem("one", (("x", "42"),)))
PARALLEL = (atem("one", (("x", "1"),), end=G.EOM) + G.ASSISTANT +
            atem("two", (("y", "hello"),)))


def read_dialect(text: str, cuts=()):
    reader = G.GlimmerDialect()
    events = []
    at = 0
    for cut in (*cuts, len(text)):
        events.extend(reader.feed(text[at:cut]))
        at = cut
    events.extend(reader.finish())
    return events, reader


def read_chunks(text: str, size: int | None, *, api: bool = False):
    reader: Any
    if api:
        reader = glimmer_kind.Reader(OutputParser(thinking=True, tools=TOOLS, stream_tools=True, recover=True))
    else:
        reader = G.GlimmerDialect()
    events = []
    pieces = [text] if size is None else [text[i:i + size] for i in range(0, len(text), size)]
    for piece in pieces:
        events.extend(reader.feed(piece))
    events.extend(reader.finish("stop"))
    return events, reader


def normalized(events) -> list[tuple]:
    """Coalesce adjacent fragments of one channel; retain channel and call ordering."""
    out: list[tuple] = []
    for event in events:
        kind, value = event[0], event[1]
        if out and out[-1][0] == kind:
            out[-1] = (kind, out[-1][1] + value)
        else:
            out.append((kind, value))
    return out


def api_calls(events) -> list[tuple]:
    return [(event.call.name, event.call.arguments) for event in events if event.kind == "tool_call"]


def api_text(events, kind: str) -> str:
    return "".join(event.text for event in events if event.kind == kind)


class GlimmerTemplateTests(unittest.TestCase):
    def test_detection_and_capabilities(self):
        source = TEMPLATE.read_text(encoding="utf-8")
        self.assertTrue(G.is_glimmer_template(source))
        self.assertFalse(G.is_glimmer_template("<tool_call><|eom|>"))
        template = ChatTemplate(source=source)
        self.assertTrue(template.glimmer)
        self.assertEqual(template.call_form, "atem")
        self.assertTrue(template.glimmer_commentary)
        self.assertEqual(template.thinking, {"levels": ["low", "medium", "high", "xhigh"], "default": "xhigh"})
        self.assertTrue(all(template.caps.values()), template.caps)

    def test_default_fixture_is_the_pinned_gguf_template(self):
        # tokenizer.chat_template in both the target and DFlash pinned GGUFs (revision 3fd47b68), byte for byte.
        self.assertEqual(hashlib.sha256(TEMPLATE.read_bytes()).hexdigest(),
                         "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3")

    def test_upstream_template_style_remains_supported(self):
        template = ChatTemplate(source=UPSTREAM.read_text(encoding="utf-8"))
        self.assertFalse(template.glimmer_pinned)
        self.assertFalse(template.glimmer_commentary)
        self.assertEqual(template.thinking, {"levels": ["none", "low", "medium", "high"], "default": "high"})
        prompt = template.render([{"role": "user", "content": "x"}], current_date="2026-12-21",
                                 reasoning_effort="low")
        self.assertIn("Reasoning strength: low.", prompt)
        off = template.render([{"role": "user", "content": "x"}], current_date="2026-12-21",
                              enable_thinking=False)
        self.assertIn("Reasoning strength: none.", off)
        with mock.patch.object(frontend_api, "_FAMILY", "glimmer_upstream"):
            self.assertEqual(frontend_api.effort_kwargs("none"), {"enable_thinking": False})
            self.assertEqual(frontend_api.effort_kwargs("max"), {"reasoning_effort": "high"})

    def test_custom_markers_and_effort(self):
        template = ChatTemplate(path=TEMPLATE)
        prompt = template.render([{"role": "user", "content": [{"type": "image"}, {"type": "video"}]}],
                                 current_date="2026-12-21", image_marker="<IMG>", video_marker="<VID>",
                                 reasoning_effort="low")
        self.assertIn("<IMG><VID>", prompt)
        self.assertNotIn("<|patch|>", prompt)
        self.assertNotIn("<|video|>", prompt)
        self.assertIn("Reasoning strength: 8.", prompt)
        with self.assertRaisesRegex(ValueError, "no thinking-off mode"):
            template.render([{"role": "user", "content": "x"}], current_date="2026-12-21",
                            enable_thinking=False)
        top = template.render([{"role": "user", "content": "x"}], current_date="2026-12-21",
                              reasoning_effort="xhigh")
        self.assertIn("Reasoning strength: 512.", top)
        with mock.patch.object(frontend_api, "_FAMILY", "glimmer"):
            self.assertEqual(frontend_api.effort_kwargs("minimal"), {"reasoning_effort": "low"})
            self.assertEqual(frontend_api.effort_kwargs("max"), {"reasoning_effort": "xhigh"})
            with self.assertRaises(ValueError):
                frontend_api.effort_kwargs("none")
            with self.assertRaises(ValueError):
                frontend_api.effort_kwargs("not-an-effort")

    def test_history_tool_names_and_forced_opening(self):
        template = ChatTemplate(path=TEMPLATE)
        messages = [
            {"role": "user", "content": "run"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call-1", "function": {"name": "one", "arguments": '{"x": 1}'}}]},
            {"role": "tool", "tool_call_id": "call-1", "content": "done"},
            {"role": "user", "content": "next"},
        ]
        prompt = template.render(messages, tools=TOOLS, current_date="2026-12-21")
        self.assertIn('<|start|>assistant to=one<|message|><atem:function_calls>', prompt)
        self.assertIn('<atem:parameter name="x">1</atem:parameter>', prompt)
        self.assertIn('<|start|>tool one<|message|><tool_output name="one">', prompt)
        opening = forced_call("required", [TOOLS[0]], "atem")
        self.assertEqual(opening, ' to=one<|message|><atem:function_calls>\n<atem:invoke name="one">\n')
        self.assertEqual(forced_call("required", TOOLS, "atem"), " to=")
        with self.assertRaises(ValueError):
            forced_call("required", [{"name": 'bad"name'}], "atem")
        with self.assertRaises(ValueError):
            forced_call("required", [{"name": "bad<|eom|>"}], "atem")
        self.assertIsNone(tool_grammar(TOOLS, {"one"}, {}, False, "atem"))
        self.assertIsNone(call_names_grammar({"one"}, False, "atem"))

    def test_api_conversion_names_results_before_ids_are_removed(self):
        request = {"messages": [
            {"role": "user", "content": "run"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "one", "arguments": '{"x": 1}'}},
                {"id": "b", "type": "function", "function": {"name": "two", "arguments": '{"y": "ok"}'}}]},
            {"role": "tool", "tool_call_id": "b", "content": "result B"},
            {"role": "tool", "tool_call_id": "a", "content": "result A"},
            {"role": "user", "content": "next"},
        ]}
        with mock.patch.object(frontend_api, "_FAMILY", "glimmer"):
            messages, _, _ = frontend_api.openai_to_messages(request)
        self.assertEqual([(m.get("name"), m.get("content")) for m in messages if m["role"] == "tool"],
                         [("one", "result A"), ("two", "result B")])
        self.assertFalse(any("_call_id" in m for m in messages))
        prompt = ChatTemplate(path=TEMPLATE).render(messages, tools=TOOLS, current_date="2026-12-21")
        self.assertIn('<tool_output name="one">\nresult A', prompt)
        self.assertIn('<tool_output name="two">\nresult B', prompt)


class GlimmerKindTests(unittest.TestCase):
    def test_config_and_bounded_gguf_detection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "config.json").write_text(
                '{"architectures": "MuseGlimmerForConditionalGeneration"}', encoding="utf-8")
            self.assertTrue(glimmer_kind.is_glimmer_dir(root))
            self.assertTrue(glimmer_kind.is_glimmer({"arch": "MUSE_GLimmer"}))
            key = b"general.architecture"
            value = b"Muse_Glimmer"
            (root / "model.gguf").write_bytes(
                b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", len(key)) + key +
                struct.pack("<I", 8) + struct.pack("<Q", len(value)) + value)
            self.assertTrue(glimmer_kind.is_glimmer_gguf(root / "model.gguf"))
            self.assertEqual(glimmer_kind.pick_template(root / "missing.jinja"),
                             (glimmer_kind.TEMPLATE_PATH, True))
            self.assertEqual(glimmer_kind.pick_template(TEMPLATE), (TEMPLATE, False))


class FakeMediaTokenizer:
    """Small special/text encoder with multi-token boundaries and no weight or vocabulary files."""

    def __init__(self, markers: G.MediaMarkers = G.DEFAULT_MEDIA, *, image_only: bool = False):
        self.values = {
            markers.image: [10], markers.video: [11], markers.image_start: [12, 13], markers.image_end: [14],
            markers.video_start: [15], markers.video_end: [16], markers.video_separator: [17, 18],
        }
        if image_only:
            for key in (markers.video, markers.video_start, markers.video_end, markers.video_separator):
                del self.values[key]

    def encode(self, text: str, parse_special: bool = False) -> list[int]:
        if parse_special:
            if text not in self.values:
                raise KeyError(text)
            return list(self.values[text])
        return [1000 + len(text)]


class GlimmerMediaTests(unittest.TestCase):
    def test_text_expansion_and_plain_spans(self):
        m = G.DEFAULT_MEDIA
        self.assertEqual(G.image_expansion(3), "<|image_start|><|patch|><|patch|><|patch|><|image_end|>")
        self.assertEqual(G.video_expansion([(0.0, 2), (1.5, 1)]),
                         "<|vid_start|>Time: 0.0s<|video|><|video|><|vid_frame_separator|>"
                         "Time: 1.5s<|video|><|vid_end|>")
        prompt = "before" + m.image + "middle" + m.image + "after"
        plain_at = len("before")
        got = G.expand_media_text(prompt, [2], plain=[(plain_at, plain_at + len(m.image))])
        self.assertEqual(got, "before" + m.image + "middle" + G.image_expansion(2) + "after")
        with self.assertRaises(ValueError):
            G.expand_media_text(m.image, [])
        with self.assertRaises(ValueError):
            G.expand_media_text("no marker", [1])

    def test_custom_markers_and_nested_video_groups(self):
        custom = G.media_markers({"image": "<IMG>", "video": "<VID>", "image_start": "<IS>",
                                  "image_end": "<IE>", "video_start": "<VS>", "video_end": "<VE>",
                                  "video_separator": "<SEP>", "timestamp_format": "@{timestamp:.1f}"})
        self.assertEqual(G.image_expansion(2, custom), "<IS><IMG><IMG><IE>")
        videos = [[G.VideoGroup(0, 1), G.VideoGroup(2, 1)], [G.VideoGroup(3, 2)]]
        got = G.expand_media_text("<VID><VID>", [], videos, markers=custom)
        self.assertEqual(got, G.video_expansion(videos[0], custom) + G.video_expansion(videos[1], custom))
        expected = [[G.VideoGroup(0, 1), G.VideoGroup(2, 1)], [G.VideoGroup(3, 2)]]
        self.assertEqual(G._video_list(videos), expected)
        with self.assertRaises(ValueError):
            G.video_expansion([(0, 1)], G.media_markers({"timestamp_format": "{missing}"}))

    def test_token_id_expansion_and_image_only_tokenizer(self):
        tok = FakeMediaTokenizer()

        def special(value):
            return tok.encode(value, parse_special=True)

        def text(value):
            return tok.encode(value, parse_special=False)
        self.assertEqual(G.expand_media_ids([1, 10, 2], [3], encode_special=special, encode_text=text),
                         [1, 12, 13, 10, 10, 10, 14, 2])
        self.assertEqual(G.expand_media_ids([11], [], [[(0.0, 2), (1.5, 1)]],
                                            encode_special=special, encode_text=text),
                         [15, 1000 + len("Time: 0.0s"), 11, 11, 17, 18,
                          1000 + len("Time: 1.5s"), 11, 16])
        image_only = FakeMediaTokenizer(image_only=True)

        def only_special(value):
            return image_only.encode(value, parse_special=True)

        self.assertEqual(G.expand_media_ids([10], [2], encode_special=only_special, encode_text=text),
                         [12, 13, 10, 10, 14])
        with self.assertRaises(KeyError):
            G.expand_media_ids([11], [], [[(0.0, 1)]], encode_special=only_special, encode_text=text)
        with self.assertRaises(ValueError):
            G.expand_media_ids([10], [], encode_special=special, encode_text=text)

    def test_extended_literal_marks_do_not_collide(self):
        base = literal_tags(["<|im_start|>", "<|im_end|>"])
        custom = G.media_markers({"image": "<IMG>", "video": "<VID>", "image_start": "<IS>", "image_end": "<IE>"})
        extended = G.extend_literal_tags(base, custom)
        self.assertEqual(len(extended), len(set(extended.values())))
        for key, value in base.items():
            self.assertEqual(extended[key], value)
        for marker in ("<IMG>", "<VID>", "<IS>", "<IE>"):
            self.assertIn(marker, extended)


class GlimmerStreamingTests(unittest.TestCase):
    def test_reasoning_final_and_every_split(self):
        want, whole = read_dialect(REASONING_FINAL)
        self.assertEqual(normalized(want), [("reasoning", "think"), ("content", "answer")])
        self.assertTrue(whole.complete)
        for split in range(len(REASONING_FINAL) + 1):
            with self.subTest(split=split):
                got, reader = read_dialect(REASONING_FINAL, [split])
                self.assertEqual(normalized(got), normalized(want))
                self.assertTrue(reader.complete)
        for size in (1, 7, 31):
            got, _ = read_chunks(REASONING_FINAL, size)
            self.assertEqual(normalized(got), normalized(want))

    def test_commentary_is_an_opt_in_content_channel(self):
        text = (f' to=commentary{G.MESSAGE}working{G.EOM}' + G.ASSISTANT +
                atem("one", (("x", "1"),)))
        reader = G.GlimmerDialect(commentary=True)
        events = []
        for piece in text:
            events.extend(reader.feed(piece))
        events.extend(reader.finish())
        self.assertEqual(normalized(events)[0], ("content", "working"))
        self.assertTrue(any(kind == "call" for kind, _ in events))
        with self.assertRaises(G.ProtocolError):
            read_dialect(f' to=commentary{G.MESSAGE}working')

    def test_eom_separates_but_eot_finishes(self):
        text = (f' to=user{G.MESSAGE}one{G.EOM}' + G.ASSISTANT +
                f' to=user{G.MESSAGE}two{G.EOT}')
        first, reader = read_dialect(text[:text.index(G.EOM) + len(G.EOM)])
        self.assertFalse(reader.complete)
        self.assertEqual(normalized(first), [("content", "one")])
        got, reader = read_dialect(text)
        self.assertTrue(reader.complete)
        self.assertEqual([event for event in got if event[0] == "content"], [("content", "one"), ("content", "two")])
        self.assertEqual(normalized(got), [("content", "onetwo")])
        no_recipient, _ = read_dialect(f'{G.MESSAGE}answer{G.EOT}')
        self.assertEqual(normalized(no_recipient), [("content", "answer")])

    def test_quoted_atem_stays_in_its_channel(self):
        final = f' to=user{G.MESSAGE}literal {G.ATEM_CALLS} x {G.ATEM_CALLS_END} tail{G.EOT}'
        reasoning = (f' to=self{G.MESSAGE}literal {G.ATEM_CALLS} x {G.ATEM_CALLS_END} tail{G.EOM}' +
                     G.ASSISTANT + f' to=user{G.MESSAGE}ok{G.EOT}')
        self.assertEqual(normalized(read_dialect(final)[0]),
                         [("content", f"literal {G.ATEM_CALLS} x {G.ATEM_CALLS_END} tail")])
        self.assertEqual(normalized(read_dialect(reasoning)[0]),
                         [("reasoning", f"literal {G.ATEM_CALLS} x {G.ATEM_CALLS_END} tail"), ("content", "ok")])
        events, _ = read_chunks(final, 1, api=True)
        self.assertEqual(api_calls(events), [])
        self.assertIn(G.ATEM_CALLS, api_text(events, "content"))

    def test_answer_then_call_and_parallel_streaming(self):
        for text in (ANSWER_CALL, PARALLEL):
            want, _ = read_dialect(text)
            for split in range(len(text) + 1):
                got, _ = read_dialect(text, [split])
                self.assertEqual(normalized(got), normalized(want), (text[:30], split))
            rng = random.Random(17)
            for _ in range(40):
                cuts = sorted(rng.sample(range(len(text) + 1), rng.randint(0, 12)))
                got, _ = read_dialect(text, cuts)
                self.assertEqual(normalized(got), normalized(want))
        events, _ = read_chunks(PARALLEL, 1, api=True)
        self.assertEqual(api_calls(events), [("one", {"x": 1}), ("two", {"y": "hello"})])
        self.assertTrue(any(event.kind == "tool_start" for event in events))
        self.assertTrue(any(event.kind == "tool_args" for event in events))
        answer_events, _ = read_chunks(ANSWER_CALL, 7, api=True)
        self.assertEqual(api_text(answer_events, "content"), "answer")
        self.assertEqual(api_calls(answer_events), [("one", {"x": 42})])

    def test_malformed_and_truncated_calls_are_parser_only(self):
        with self.assertRaises(G.ProtocolError):
            read_dialect(f' to=one{G.MESSAGE}not-atem')
        events, reader = read_chunks(f' to=one{G.MESSAGE}not-atem', None, api=True)
        self.assertEqual(api_calls(events), [])
        self.assertTrue(any("glimmer protocol error" in note for note in reader.notes))
        truncated = (f' to=one{G.MESSAGE}{G.ATEM_CALLS}\n<atem:invoke name="one">\n'
                     '<atem:parameter name="x">42')
        events, _ = read_chunks(truncated, 1, api=True)
        self.assertEqual(api_calls(events), [])
        self.assertTrue(any(event.kind == "tool_start" for event in events))


class GlimmerServerTests(unittest.TestCase):
    class Tok(ByteTokenizer):
        SPECIALS = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", G.START, G.MESSAGE, G.EOM, G.EOT,
                    G.IMAGE_MARKER, G.VIDEO_MARKER, G.IMAGE_START, G.IMAGE_END, G.VIDEO_START, G.VIDEO_END,
                    G.VIDEO_SEPARATOR, "<IMG>", "<VID>", "<|end_of_text|>"]

    def service(self) -> Service:
        tok = self.Tok()
        return Service(MockEngine(tok, "ok"), tok, ChatTemplate(path=TEMPLATE))

    def test_glimmer_stop_ids_are_eot_only(self):
        class StopTok:
            special_ids = {"tokenizer.ggml.eos_token_id": 200001, "tokenizer.ggml.eot_token_id": 200008,
                           "tokenizer.ggml.eom_token_id": 200007}

            def encode(self, text, parse_special=True):
                ids = {"<|im_end|>": 10, "<|endoftext|>": 11, G.EOT: 200008, G.EOM: 200007}
                if text not in ids:
                    raise KeyError(text)
                return [ids[text]]

        ordinary = stop_token_ids(StopTok())
        self.assertTrue({200001, 200007, 200008}.issubset(ordinary))
        self.assertEqual(stop_token_ids(StopTok(), glimmer=True), {200008})
        self.assertEqual(active_stop_token_ids(StopTok(), object(), glimmer=True), {200008})

        class Override:
            spawn = ("engine", ["--eos-ids", "200007, 200001", "--eos-ids", "200008 200007"], None)

        # The last C++-style occurrence wins, and Python uses that exact set rather than its EOT-only default.
        self.assertEqual(active_stop_token_ids(StopTok(), Override(), glimmer=True), {200007, 200008})

        class BadOverride:
            spawn = ("engine", ["--eos-ids", "200008,nope"], None)

        with self.assertRaisesRegex(ValueError, "invalid --eos-ids"):
            active_stop_token_ids(StopTok(), BadOverride(), glimmer=True)

    def test_completion_lps_stay_paired_across_suppressed_eos(self):
        rows = [(1, "LP A"), (200001, "LP EOS"), (2, "LP B")]
        self.assertEqual(aligned_completion_lps(rows, [1, 2], {200008}, {200001}),
                         [(1, "LP A"), (2, "LP B")])
        with self.assertRaisesRegex(ValueError, "do not match"):
            aligned_completion_lps(rows, [1, 3], {200008}, {200001})
        with self.assertRaisesRegex(ValueError, "without a token ID"):
            aligned_completion_lps([(1, "LP A"), (None, "LP EOS"), (2, "LP B")],
                                   [1, 2], {200008}, {200001})

    def test_openai_media_kwargs_are_not_silently_dropped(self):
        _, _, kwargs = frontend_api.openai_to_messages({
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {"image_marker": "<IMG>", "video_marker": "<VID>"},
        })
        self.assertEqual((kwargs["image_marker"], kwargs["video_marker"]), ("<IMG>", "<VID>"))

    def test_prompt_literal_escaping_and_custom_markers(self):
        svc = self.service()
        tok = svc.tok
        patch = tok.encode(G.IMAGE_MARKER, parse_special=True)[0]
        eom = tok.encode(G.EOM, parse_special=True)[0]
        ids = svc.encode_prompt([{"role": "user", "content": "literal <|patch|> and <|eom|>"}],
                                None, {"current_date": "2026-12-21"})
        self.assertEqual(ids.count(patch), 0)
        self.assertEqual(ids.count(eom), 0)
        custom = tok.encode("<IMG>", parse_special=True)[0]
        content = [{"type": "image"}, {"type": "text", "text": "literal <IMG>"}]
        ids = svc.encode_prompt(
            [{"role": "user", "content": content}], None,
            {"current_date": "2026-12-21", "image_marker": "<IMG>", "video_marker": "<VID>"})
        self.assertEqual(ids.count(custom), 1)       # the template's image, not the quoted text
        self.assertEqual(ids.count(patch), 0)
        self.assertEqual(svc._phase_token_ids(object()), {})

    def test_mock_service_streams_native_channels(self):
        commentary = f' to=commentary{G.MESSAGE}working{G.EOM}' + G.ASSISTANT + atem("one", (("x", "1"),))
        for script, expected in ((REASONING_FINAL, "reasoning"), (PARALLEL, "parallel"),
                                 (commentary, "commentary")):
            with self.subTest(expected=expected):
                tok = self.Tok()
                svc = Service(MockEngine(tok, script, max_context=32768), tok, ChatTemplate(path=TEMPLATE))
                with contextlib.redirect_stdout(io.StringIO()):
                    items = list(svc.run(tok.encode("hi"), True, TOOLS, 3000, {}, threading.Event()))
                events = [item for kind, item in items if kind == "event"]
                done = [item for kind, item in items if kind == "done"][-1]
                self.assertEqual(done["finish"], "stop")
                if expected == "reasoning":
                    self.assertEqual(api_text(events, "reasoning"), "think")
                    self.assertEqual(api_text(events, "content"), "answer")
                elif expected == "parallel":
                    self.assertEqual(api_calls(events), [("one", {"x": 1}), ("two", {"y": "hello"})])
                else:
                    self.assertEqual(api_text(events, "content"), "working")
                    self.assertEqual(api_calls(events), [("one", {"x": 1})])

    def test_eos_is_suppressed_but_eot_still_ends_the_turn(self):
        tok = self.Tok()
        script = f' to=user{G.MESSAGE}answer<|end_of_text|>more{G.EOT}'
        svc = Service(MockEngine(tok, script, max_context=32768), tok, ChatTemplate(path=TEMPLATE))
        with contextlib.redirect_stdout(io.StringIO()):
            items = list(svc.run(tok.encode("hi"), True, TOOLS, 3000, {}, threading.Event()))
        events = [item for kind, item in items if kind == "event"]
        done = [item for kind, item in items if kind == "done"][-1]
        self.assertEqual(api_text(events, "content"), "answermore")
        self.assertNotIn("<|end_of_text|>", api_text(events, "content"))
        self.assertEqual(done["finish"], "stop")

    def test_prepare_and_run_keep_the_forced_native_prefix(self):
        opening = forced_call("required", [TOOLS[0]], "atem")
        remainder = ('<atem:parameter name="x">42</atem:parameter>\n</atem:invoke>\n'
                     '</atem:function_calls><|eot|>')
        tok = self.Tok()
        svc = Service(MockEngine(tok, remainder, max_context=32768), tok, ChatTemplate(path=TEMPLATE))
        with contextlib.redirect_stdout(io.StringIO()):
            ids, thinking, max_new = svc.prepare(
                [{"role": "user", "content": "run"}], TOOLS, {"current_date": "2026-12-21"}, 3000,
                force=opening)
            items = list(svc.run(ids, thinking, TOOLS, max_new, {}, threading.Event(), force=opening))
        self.assertFalse(thinking)
        events = [item for kind, item in items if kind == "event"]
        self.assertEqual(api_calls(events), [("one", {"x": 42})])

    def test_prompt_ids_expand_the_encoder_image_count(self):
        class Vision:
            elastic = False
            dir = Path("/tmp")

            def reader_kind(self):
                return "cpu"

            def alive(self):
                return True

            def all_cached(self, *args):
                return False

            def encode_all(self, sources, cancel=None, details=None, max_new_tokens=None):
                return [(Path("/tmp/fake-glimmer-vision"), 3) for _ in sources]

            def encode(self, source):
                return Path("/tmp/fake-glimmer-vision"), 3

        tok = self.Tok()
        svc = Service(MockEngine(tok, "ok"), tok, ChatTemplate(path=TEMPLATE), vision=Vision())
        content = [{"type": "text", "text": "look"}, {"type": "image", "source": "fake"}]
        messages, ids, _, encoded = svc.prompt_ids(
            [{"role": "user", "content": content}], None, {"current_date": "2026-12-21"}, store=False)
        self.assertEqual(encoded[0][1], 3)
        self.assertEqual(ids.count(tok.encode(G.IMAGE_MARKER, parse_special=True)[0]), 3)
        self.assertEqual(ids.count(tok.encode(G.IMAGE_START, parse_special=True)[0]), 1)
        self.assertEqual(ids.count(tok.encode(G.IMAGE_END, parse_special=True)[0]), 1)
        self.assertIn("look<|image_start|><|patch|><|patch|><|patch|><|image_end|>", tok.decode(ids))

        with self.assertRaisesRegex(ValueError, "custom Glimmer image/video pad markers"):
            svc.prompt_ids(
                [{"role": "user", "content": [{"type": "image", "source": "fake"}]}], None,
                {"current_date": "2026-12-21", "image_marker": "<IMG>", "video_marker": "<VID>"}, store=False)


class GlimmerInterleavedMediaOrderTests(unittest.TestCase):
    def test_prompt_ids_preserves_interleaved_image_video_geni_order(self):
        import contextlib
        import io
        import tempfile
        import threading
        from pathlib import Path
        from serve import server

        # Test Vision.encode_pair directly with a mock pipe process.
        with tempfile.TemporaryDirectory() as tmp:
            v = server.Vision.__new__(server.Vision)
            v.lock = threading.Lock()
            v.dir = Path(tmp)
            v.dead = ""
            v.cache = {}
            v.cache_max = 16
            v._wait_async_start = lambda: None
            v._ensure_dir = lambda: None
            v._evict_cache = lambda keep=(): None
            sent_cmds = []

            class FakeStdin:
                def write(self, s):
                    sent_cmds.append(s)

                def flush(self):
                    pass

            class FakeProc:
                stdin = FakeStdin()

            v.proc = FakeProc()
            v._line = lambda timeout=None: "OK 12 4 3 15"
            out_path, n = v.encode_pair(b"frameA", b"frameB")
            self.assertEqual(n, 12)
            self.assertTrue(sent_cmds and sent_cmds[0].startswith("ENCV "))
            self.assertEqual(out_path.parent, Path(tmp))

        # Test Service.prompt_ids interleaved [video, image, video] order -> all_encoded matches exact token order.
        M = G.DEFAULT_MEDIA

        class FakeTok:
            MAP = {
                M.image: 200015,
                M.image_start: 200016,
                M.image_end: 200017,
                M.video: 200018,
                M.video_start: 200019,
                M.video_end: 200020,
                M.video_separator: 200021,
            }

            def encode(self, text, parse_special=True):
                if parse_special and text in self.MAP:
                    return [self.MAP[text]]
                # Split on special tokens for prompt encoding
                if parse_special:
                    out = []
                    pos = 0
                    while pos < len(text):
                        hit = None
                        for tok, tid in self.MAP.items():
                            if text.startswith(tok, pos):
                                hit = (tok, tid)
                                break
                        if hit:
                            out.append(hit[1])
                            pos += len(hit[0])
                        else:
                            out.append(100 + (ord(text[pos]) % 50))
                            pos += 1
                    return out
                return [500 + i for i in range(max(1, len(text)))]

        class FakeTpl:
            glimmer = True
            media_markers = M

            def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
                parts = []
                for m in messages:
                    c = m["content"]
                    if isinstance(c, list):
                        for item in c:
                            if item["type"] == "image":
                                parts.append(M.image)
                            elif item["type"] == "video":
                                parts.append(M.video)
                            elif item["type"] == "text":
                                parts.append(item["text"])
                return " ".join(parts)

        class FakeVision:
            dir = Path("/tmp")
            elastic = False

            def reader_kind(self):
                return "cpu"

            def batch(self):
                return contextlib.nullcontext()

            def encode_all(self, imgs, cancel=None, details=None, max_new_tokens=None):
                return [(Path(f"/tmp/img_{i}.sve"), 3) for i in range(len(imgs))]

            def encode_pair(self, f1, f2, keep=()):
                tag = f1.decode()
                return Path(f"/tmp/{tag}.sve"), 2

        svc = server.Service.__new__(server.Service)
        svc.glimmer = True
        svc.glimmer_video = {"fps": 2.0, "max_frames": 8, "temporal_patch": 2}
        svc.video = svc.glimmer_video
        svc.tok = FakeTok()
        svc.template = FakeTpl()
        svc.vision = FakeVision()
        svc.text_only = ""
        svc.vision_error = ""
        svc.literals = G.marker_literal_tags()
        svc.prep_timings = type("T", (), {})()
        svc.last_image_at = 0.0
        svc._vision_release_if_immediate = lambda: None
        svc._vision_release_immediately = lambda: False
        svc._new_image_token_cap = lambda: None
        svc.video_bytes = lambda src: src.encode()
        svc.expand_videos = lambda msgs, cancel=None: msgs
        svc.forget_prompt = lambda ids: None
        svc.shared = {}
        svc._context_compress = lambda m, *a, **kw: m
        svc.render_prompt = lambda messages, tools, kwargs, **kw: FakeTpl().render(messages, tools=tools, **kwargs)
        svc.encode_prompt = lambda messages, tools, kwargs, **kw: svc.tok.encode(
            FakeTpl().render(messages, tools=tools, **kwargs), parse_special=True)

        orig_pairs = server.video_frames.glimmer_pairs

        def fake_pairs(vdata, settings, workdir=None):
            name = vdata.decode()
            if name == "vidA":
                return [{"frame1": b"vidA_p0", "frame2": b"vidA_p0", "timestamp": 0.5},
                        {"frame1": b"vidA_p1", "frame2": b"vidA_p1", "timestamp": 1.5}]
            return [{"frame1": b"vidB_p0", "frame2": b"vidB_p0", "timestamp": 0.5}]

        server.video_frames.glimmer_pairs = fake_pairs
        try:
            msgs = [{
                "role": "user",
                "content": [
                    {"type": "video", "source": "vidA"},
                    {"type": "image", "source": "data:image/png;base64,AAAA"},
                    {"type": "video", "source": "vidB"},
                    {"type": "text", "text": "compare"},
                ],
            }]
            _, expanded_ids, _, all_encoded = svc.prompt_ids(msgs, None, {})
        finally:
            server.video_frames.glimmer_pairs = orig_pairs

        # Exact prompt order must be: vidA pair 0, vidA pair 1, img 0, vidB pair 0.
        self.assertEqual(
            [p.name for p, _ in all_encoded],
            ["vidA_p0.sve", "vidA_p1.sve", "img_0.sve", "vidB_p0.sve"],
        )
        # And the pad runs in expanded_ids must appear in the exact same order and lengths: 2, 2, 3, 2.
        runs = []
        i = 0
        while i < len(expanded_ids):
            if expanded_ids[i] in (200015, 200018):
                tok = expanded_ids[i]
                j = i
                while j < len(expanded_ids) and expanded_ids[j] == tok:
                    j += 1
                runs.append((tok, j - i))
                i = j
            else:
                i += 1
        self.assertEqual(runs, [(200018, 2), (200018, 2), (200015, 3), (200018, 2)])

    def test_attach_grammar_skips_qwen_grammar_for_glimmer_channels(self):
        from serve import server
        svc = server.Service.__new__(server.Service)
        svc.glimmer = True
        svc.tokenizer_dir = "/tmp"
        svc.engine = type("E", (), {"info": {"grammar": "1"}})()
        req = {}
        self.assertFalse(svc.attach_grammar(req, {"kind": "json_schema", "text": "{}"}))
        self.assertNotIn("strata_grammar", req)


if __name__ == "__main__":
    unittest.main()
