# SPDX-License-Identifier: LGPL-3.0-or-later
"""NemoChonk (Mistral 5 / Pixtral) vision tests: [IMG] / [IMG_END] prompt expansion, literal escaping,
multi-image & tool-result images, and solo GENI + concurrent BGENI (nc_slots=2) wire protocol.

Run from engine/:
    python3 -m unittest serve.test_nemochonk_vision
"""
from __future__ import annotations

import json
from pathlib import Path
import struct
import sys
import tempfile
import threading
import unittest
from unittest import mock
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from serve import mistral5, server  # noqa: E402
from serve.frontend import ChatTemplate, openai_to_messages  # noqa: E402
from serve.test_nc_slots import FAKE_NC  # noqa: E402


def normalize_openai(messages: list[dict]) -> list[dict]:
    return openai_to_messages({"messages": messages})[0]


FIXTURE_TEMPLATE = Path(__file__).resolve().parent / "fixtures" / "nemochonk" / "chat_template.jinja"

# Simplified Unsloth-style template with single trailing user image moved before text (ns.img_first).
UNSLOTH_IMG_FIRST_TEMPLATE = (
    "{{- bos_token -}}"
    "{%- for m in messages -%}"
    "{%- if m.role == 'user' -%}"
    "{%- set parts = m.content if m.content is iterable and m.content is not string else [] -%}"
    "{%- set imgs = parts | selectattr('type', 'in', ['image', 'image_url']) | list -%}"
    "{%- set txts = parts | selectattr('type', 'equalto', 'text') | list -%}"
    "{%- set img_first = (imgs | length == 1) and (txts | length > 0)"
    " and parts[-1].type in ['image', 'image_url'] -%}"
    "{{- '[INST]' + ('[IMG]' if img_first else '') -}}"
    "{%- if m.content is string -%}{{- m.content -}}"
    "{%- else -%}"
    "{%- for p in m.content -%}"
    "{%- if p.type == 'text' -%}{{- p.text -}}"
    "{%- elif p.type in ['image', 'image_url'] and not img_first -%}{{- '[IMG]' -}}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- endif -%}"
    "{{- '[/INST]' -}}"
    "{%- elif m.role == 'assistant' -%}"
    "{%- if m.content is string -%}{{- m.content -}}{%- endif -%}"
    "{%- for c in (m.tool_calls or []) -%}"
    "{{- '[TOOL_CALLS]' + c.function.name + '[ARGS]' + (c.function.arguments or '{}') -}}"
    "{%- endfor -%}"
    "{{- eos_token -}}"
    "{%- elif m.role == 'tool' -%}"
    "{{- '[TOOL_RESULTS]' -}}"
    "{%- if m.content is string -%}{{- m.content -}}"
    "{%- else -%}{%- for p in m.content -%}"
    "{%- if p.type == 'text' -%}{{- p.text -}}"
    "{%- elif p.type in ['image', 'image_url'] -%}{{- '[IMG]' -}}{%- endif -%}"
    "{%- endfor -%}{%- endif -%}"
    "{{- '[/TOOL_RESULTS]' -}}"
    "{%- endif -%}"
    "{%- endfor -%}"
)


class Mistral5ByteTokenizer:
    """Minimal deterministic tokenizer matching NemoChonk's real control token IDs (1..18, 34..37)."""

    SPECIALS = {
        "<s>": 1,
        "</s>": 2,
        "[INST]": 3,
        "[/INST]": 4,
        "[AVAILABLE_TOOLS]": 5,
        "[/AVAILABLE_TOOLS]": 6,
        "[TOOL_RESULTS]": 7,
        "[/TOOL_RESULTS]": 8,
        "[TOOL_CALLS]": 9,
        "[IMG]": 10,
        "[IMG_BREAK]": 12,
        "[IMG_END]": 13,
        "[SYSTEM_PROMPT]": 17,
        "[/SYSTEM_PROMPT]": 18,
        "[THINK]": 34,
        "[/THINK]": 35,
        "[MODEL_SETTINGS]": 36,
        "[/MODEL_SETTINGS]": 37,
        "[ARGS]": 38,
    }
    BYTE0 = 100

    def __init__(self):
        self.eos = {2}
        self.bos_token = "<s>"
        self.eos_token = "</s>"
        self.rev = {v: k for k, v in self.SPECIALS.items()}

    def control_literals(self) -> list[str]:
        return list(self.SPECIALS.keys())

    def encode(self, text: str, parse_special: bool = True, plain=()) -> list[int]:
        if not parse_special:
            return [self.BYTE0 + b for b in text.encode("utf-8")]
        plain_spans = sorted(plain) if plain else []
        out: list[int] = []
        i, n = 0, len(text)
        p_idx = 0
        ordered = sorted(self.SPECIALS.items(), key=lambda kv: -len(kv[0]))
        while i < n:
            if p_idx < len(plain_spans) and i == plain_spans[p_idx][0]:
                end = plain_spans[p_idx][1]
                out.extend(self.BYTE0 + b for b in text[i:end].encode("utf-8"))
                i = end
                p_idx += 1
                continue
            matched = False
            for lit, tid in ordered:
                if text.startswith(lit, i):
                    out.append(tid)
                    i += len(lit)
                    matched = True
                    break
            if not matched:
                out.extend(self.BYTE0 + b for b in text[i].encode("utf-8"))
                i += 1
        return out

    def decode(self, ids) -> str:
        buf = bytearray()
        parts: list[str] = []
        for tid in ids:
            if tid in self.rev:
                if buf:
                    parts.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                parts.append(self.rev[tid])
            elif tid >= self.BYTE0:
                buf.append(tid - self.BYTE0)
        if buf:
            parts.append(buf.decode("utf-8", errors="replace"))
        return "".join(parts)


class FakePixtralVision:
    """Stub vision encoder returning Pixtral flattened SVE1 files (nx=rows, ny=1, dim=8)."""

    def __init__(self, workdir: Path, rows_by_src: dict[str, int]):
        self.dir = workdir
        self.rows_by_src = rows_by_src
        self.elastic = False
        self.calls: list[str] = []

    def reader_kind(self) -> str:
        return "cpu"

    def encode(self, src: str):
        self.calls.append(src)
        n_rows = self.rows_by_src.get(src, 5)
        dim = 8
        out = self.dir / f"{len(self.calls):016x}.sve"
        hdr = struct.pack("<4s4i", b"SVE1", n_rows, n_rows, 1, dim)
        out.write_bytes(hdr + struct.pack(f"<{n_rows * dim}f", *([0.25] * (n_rows * dim))))
        return out, n_rows


class FakeSoloEngine:
    def __init__(self):
        self.max_context = 131072
        self.known_ctx = 131072
        self.batch = 0
        self.info = {"vision": "1"}
        self.nc_time_sliced = False


class Mistral5ExpandUnitTest(unittest.TestCase):
    def test_expand_single_and_multi(self):
        # 3=[INST], 10=[IMG], 13=[IMG_END], 4=[/INST]
        ids = [1, 3, 10, 142, 10, 4]
        got = mistral5.expand_image_ids(ids, [("a.sve", 5), ("b.sve", 3)], 10, 13)
        self.assertEqual(got, [1, 3, 10, 10, 10, 10, 10, 13, 142, 10, 10, 10, 13, 4])

    def test_expand_mismatch_refused(self):
        with self.assertRaises(ValueError):
            mistral5.expand_image_ids([1, 3, 10, 4], [("a.sve", 5), ("b.sve", 3)], 10, 13)
        with self.assertRaises(ValueError):
            mistral5.expand_image_ids([1, 3, 10, 10, 4], [("a.sve", 5)], 10, 13)
        with self.assertRaises(ValueError):
            mistral5.expand_image_ids([1, 3, 10, 4], [("a.sve", 0)], 10, 13)


class Mistral5PromptVisionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.tok = Mistral5ByteTokenizer()

    def tearDown(self):
        self.tmp.cleanup()

    def _service(self, tpl_path: Path, rows_by_src: dict[str, int]):
        tpl = ChatTemplate(tpl_path)
        eng: object = FakeSoloEngine()
        vis: object = FakePixtralVision(self.dir, rows_by_src)
        svc = server.Service(eng, self.tok, tpl, "nemochonk-test", vision=vis)  # type: ignore[arg-type]
        return svc

    def test_single_image_expands_img_rows_plus_img_end(self):
        svc = self._service(FIXTURE_TEMPLATE, {"a.png": 5})
        msgs = normalize_openai([{
            "role": "user",
            "content": [
                {"type": "text", "text": "What is this?"},
                {"type": "image_url", "image_url": {"url": "a.png"}},
            ],
        }])
        _, ids, _, encoded = svc.prompt_ids(msgs, None, {}, None, None)
        self.assertEqual(len(encoded), 1)
        self.assertEqual(ids.count(10), 5)
        self.assertEqual(ids.count(13), 1)
        first = ids.index(10)
        self.assertEqual(ids[first:first + 6], [10, 10, 10, 10, 10, 13])

    def test_unsloth_trailing_image_first_and_multi_image(self):
        unsloth_tpl = self.dir / "unsloth.jinja"
        unsloth_tpl.write_text(UNSLOTH_IMG_FIRST_TEMPLATE, encoding="utf-8")
        svc = self._service(unsloth_tpl, {"a.png": 5, "b.png": 3})
        # Single trailing image moved before text by Unsloth template:
        msgs1 = normalize_openai([{
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe"},
                {"type": "image_url", "image_url": {"url": "a.png"}},
            ],
        }])
        _, ids1, _, _ = svc.prompt_ids(msgs1, None, {}, None, None)
        inst_pos = ids1.index(3)
        self.assertEqual(ids1[inst_pos + 1:inst_pos + 7], [10, 10, 10, 10, 10, 13])

        # Two images in one turn stay in order:
        msgs2 = normalize_openai([{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "a.png"}},
                {"type": "text", "text": " vs "},
                {"type": "image_url", "image_url": {"url": "b.png"}},
            ],
        }])
        _, ids2, _, encoded2 = svc.prompt_ids(msgs2, None, {}, None, None)
        self.assertEqual([n for _, n in encoded2], [5, 3])
        self.assertEqual(ids2.count(10), 8)
        self.assertEqual(ids2.count(13), 2)

    def test_literal_img_tokens_in_text_do_not_steal_image_slots(self):
        svc = self._service(FIXTURE_TEMPLATE, {"cat.png": 4})
        msgs = normalize_openai([{
            "role": "user",
            "content": [
                {"type": "text", "text": "Literal [IMG] and [IMG_BREAK] and [IMG_END] stay text:"},
                {"type": "image_url", "image_url": {"url": "cat.png"}},
            ],
        }])
        _, ids, _, encoded = svc.prompt_ids(msgs, None, {}, None, None)
        self.assertEqual(len(encoded), 1)
        # Only the real image produces special token IDs 10 and 13; the quoted strings are plain byte tokens.
        self.assertEqual(ids.count(10), 4)
        self.assertEqual(ids.count(12), 0)
        self.assertEqual(ids.count(13), 1)
        first = ids.index(10)
        self.assertEqual(ids[first:first + 5], [10, 10, 10, 10, 13])
        self.assertIn("Literal [IMG] and [IMG_BREAK] and [IMG_END] stay text:", self.tok.decode(ids[:first]))

    def test_tool_result_image_expands(self):
        svc = self._service(FIXTURE_TEMPLATE, {"plot.png": 6})
        msgs = normalize_openai([
            {"role": "user", "content": "Show the plot"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "render", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": [
                {"type": "text", "text": "Plot:"},
                {"type": "image_url", "image_url": {"url": "plot.png"}},
            ]},
        ])
        _, ids, _, encoded = svc.prompt_ids(msgs, None, {}, None, None)
        self.assertEqual(len(encoded), 1)
        self.assertEqual(ids.count(10), 6)
        self.assertEqual(ids.count(13), 1)
        first = ids.index(10)
        self.assertEqual(ids[first:first + 7], [10, 10, 10, 10, 10, 10, 13])


class Mistral5ConcurrentBgeniWireTest(unittest.TestCase):
    """End-to-end HTTP Service + fake engine: image (BGENI) running concurrently with text (BGEN) on nc_slots=2."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.script = self.dir / "fake_nc.py"
        self.script.write_text(FAKE_NC, encoding="utf-8")
        self.log = self.dir / "sent.log"
        self.eng = None
        self.httpd = None

    def tearDown(self):
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()
        if self.eng is not None:
            self.eng.unload()
        self.tmp.cleanup()

    def _start(self, info, slots):
        real = server.subprocess.Popen
        extra = ["--slotcount", str(slots), "--log", str(self.log)]
        for kv in info:
            extra += ["--info", kv]
        with mock.patch.object(server.subprocess, "Popen",
                               lambda cmd, **kw: real([sys.executable, str(self.script), *cmd[1:]], **kw)):
            self.eng = server.StrataEngine("strata", extra)
        tok = Mistral5ByteTokenizer()
        tpl = ChatTemplate(FIXTURE_TEMPLATE)
        vis: object = FakePixtralVision(self.dir, {"photo.png": 5})
        svc = server.Service(self.eng, tok, tpl, "nemochonk-test", vision=vis)  # type: ignore[arg-type]
        self.httpd = server.serve(svc, port=0)
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def _post(self, base: str, body: dict) -> dict:
        req = urllib.request.Request(f"{base}/v1/chat/completions",
                                     data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.loads(r.read())

    def test_solo_geni_sends_expanded_img_and_img_end(self):
        base = self._start(info=["vision=1", "img_keys=1"], slots=0)
        out = self._post(base, {
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "Count shapes"},
                {"type": "image_url", "image_url": {"url": "photo.png"}},
            ]}],
            "max_tokens": 32,
        })
        self.assertIn(out["choices"][0]["finish_reason"], ("stop", "length"))
        sent = [line for line in self.log.read_text(encoding="utf-8").splitlines() if line]
        geni = [line for line in sent if line.startswith("GENI ")]
        self.assertEqual(len(geni), 1, sent)
        self.assertIn("img_keys=", geni[0])
        self.assertIn("10,10,10,10,10,13", geni[0])

    def test_bgeni_and_bgen_run_concurrently_on_nc_slots(self):
        base = self._start(info=["nc_slots=2", "vision=1", "img_keys=1"], slots=2)
        self.assertTrue(self.eng.nc_time_sliced)
        self.assertEqual(self.eng.batch, 2)

        results: dict[str, dict] = {}
        errors: list[BaseException] = []
        barrier = threading.Barrier(2)

        def run_req(name, body):
            try:
                barrier.wait(timeout=5)
                results[name] = self._post(base, body)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        img_body = {
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "Count shapes"},
                {"type": "image_url", "image_url": {"url": "photo.png"}},
            ]}],
            "max_tokens": 32,
        }
        txt_body = {
            "messages": [{"role": "user", "content": "What is 2+2?"}],
            "max_tokens": 32,
        }

        t1 = threading.Thread(target=run_req, args=("img", img_body))
        t2 = threading.Thread(target=run_req, args=("txt", txt_body))
        t1.start()
        t2.start()
        t1.join(timeout=15)
        t2.join(timeout=15)

        self.assertEqual(errors, [])
        self.assertIn(results["img"]["choices"][0]["finish_reason"], ("stop", "length"))
        self.assertIn(results["txt"]["choices"][0]["finish_reason"], ("stop", "length"))

        sent = [line for line in self.log.read_text(encoding="utf-8").splitlines() if line]
        bgeni = [line for line in sent if line.startswith("BGENI ")]
        bgen = [line for line in sent if line.startswith("BGEN ")]
        self.assertEqual(len(bgeni), 1, sent)
        self.assertEqual(len(bgen), 1, sent)
        self.assertNotIn("ckpt=0", bgeni[0])
        self.assertIn("img_keys=", bgeni[0])
        self.assertIn("10,10,10,10,10,13", bgeni[0])
        self.assertFalse(any(line.startswith(("GEN ", "GENI ")) for line in sent), sent)


if __name__ == "__main__":
    unittest.main()
