"""ignore_eos, and the request fields a route does not know."""
from __future__ import annotations

import contextlib
import io
import json
import sys
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import serve.handler  # noqa: E402
from serve.api.logit_bias import REQUEST_KEY, checked, ignores_eos  # noqa: E402
from serve.api.openapi import unknown_fields  # noqa: E402
from serve.engine.mock import MockEngine  # noqa: E402
from serve.engine.process import ProcessEngine  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.handler_body import NOTED_MAX  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CHAT, RAW, MESSAGES, RESPONSES = "/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses"
TOOL = {"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}


class Engine(MockEngine):
    """The mock, whose replies never reach an end token that the request bans."""

    def generate(self, ids, max_new, sampling=None, *args, **kwargs):
        ProcessEngine.sampling_keys(sampling or {})          # reads the fields the real engine is sent
        banned = {t for t, b in ((sampling or {}).get(REQUEST_KEY) or {}).items() if b == -100}
        self.script = [t for t in self.reply if t not in banned] * (50 if banned else 1)
        yield from super().generate(ids, max_new, sampling, *args, **kwargs)


class Checked(unittest.TestCase):
    def test_the_end_tokens_are_banned_beside_the_requests_own_bias(self):
        self.assertEqual(checked({"logit_bias": {"5": 1, "7": 3}}, SimpleNamespace(), {7, 8}), {5: 1.0, 7: -100.0, 8: -100.0})

    def test_an_engine_that_cannot_is_named_by_the_field(self):
        started = SimpleNamespace(info={"context": 4096})
        with self.assertRaisesRegex(ValueError, "^ignore_eos: this engine build"):
            checked({}, started, {7})
        with self.assertRaisesRegex(ValueError, "^logit_bias: this engine build"):
            checked({"logit_bias": {"5": 1}}, started, {7})

    def test_the_value(self):
        self.assertFalse(ignores_eos({}, {"kind": "tools"}))
        self.assertFalse(ignores_eos({"ignore_eos": False}, {"kind": "tools"}))
        self.assertTrue(ignores_eos({"ignore_eos": True}, None))
        for bad in (1, "true", []):
            with self.assertRaisesRegex(ValueError, "ignore_eos: expected"):
                ignores_eos({"ignore_eos": bad}, None)
        with self.assertRaisesRegex(ValueError, "ignore_eos: not possible with a grammar"):
            ignores_eos({"ignore_eos": True}, {"kind": "gbnf"})


class Http(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.engine = Engine(tok, "ok", max_context=4096)
        self.engine.reply = self.engine.script
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        self.svc.gbnf_grammar = True
        self.httpd = serve.handler.serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, path, **extra):
        body = {"model": "basalt", "max_tokens": 9, **extra}
        if path == RAW:
            body.setdefault("prompt", "hi")
        elif path == RESPONSES:
            body.pop("max_tokens")
            body.setdefault("input", "hi")
        else:
            body.setdefault("messages", [{"role": "user", "content": "hi"}])
        if path == CHAT:
            body["enable_thinking"] = False
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def ends(self, path, **extra):
        code, out = self.post(path, **extra)
        self.assertEqual(code, 200, out)
        choice = out["choices"][0]
        return choice["finish_reason"], out["usage"]["completion_tokens"], \
            choice["text"] if path == RAW else choice["message"]["content"]

    def test_the_reply_runs_to_max_tokens(self):
        for path in (CHAT, RAW):
            with self.subTest(path=path):
                self.assertEqual(self.ends(path)[::2], ("stop", "ok"))
                self.assertEqual(self.ends(path, ignore_eos=False)[::2], ("stop", "ok"))
                self.assertFalse(self.engine.requests[-1][1][REQUEST_KEY])
                self.assertEqual(self.ends(path, ignore_eos=True), ("length", 9, "okokokoko"))
                self.assertEqual(self.engine.requests[-1][1][REQUEST_KEY], dict.fromkeys(self.svc.stop_ids, -100.0))

    def test_a_stop_string_still_ends_it(self):
        for path in (CHAT, RAW):
            with self.subTest(path=path):
                self.assertEqual(self.ends(path, ignore_eos=True, stop="ko")[::2], ("stop", "o"))

    def test_it_is_refused_with_a_grammar(self):
        self.svc.grammar_engine = self.svc.grammar = True
        for path, extra in ((CHAT, {"tools": [TOOL]}), (CHAT, {"response_format": {"type": "json_object"}}),
                            (CHAT, {"grammar": 'root ::= "a"'}), (RAW, {"grammar": 'root ::= "a"'})):
            with self.subTest(path=path, extra=extra):
                code, out = self.post(path, ignore_eos=True, **extra)
                self.assertEqual(code, 400, out)
                self.assertIn("ignore_eos", out["error"]["message"])
        self.assertEqual(self.engine.requests, [])

    def test_an_unknown_field_is_named_once(self):
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            for path in (CHAT, CHAT, RAW, MESSAGES, RESPONSES):
                self.assertEqual(self.post(path, min_tokens=3, top_p=0.9, user=None, **{"a\nb": 1})[0], 200)
            for n in range(NOTED_MAX + 9):
                self.assertEqual(self.post(RAW, **{f"x{n}": 1})[0], 200)
        lines = [line for line in log.getvalue().splitlines() if "does not know" in line]
        self.assertEqual(lines[:4], [f"[server] warning: {path} ignores fields it does not know: a b, min_tokens"
                                     for path in (CHAT, RAW, MESSAGES, RESPONSES)])
        self.assertEqual(len(lines), 4 + NOTED_MAX - 2)

    def test_the_schemas_name_every_field_the_routes_read(self):
        read = set()

        class Body(dict):
            def get(self, key, default=None):
                read.add(key)
                return super().get(key, default)

            def __getitem__(self, key):
                read.add(key)
                return super().__getitem__(key)

        loads = json.loads
        reader = SimpleNamespace(**{**vars(json), "loads": lambda text: Body(loads(text))})
        # read, but for the monitor's page or the check of a value alone; Messages limits its calls in tool_choice
        unused = {RAW: {"stop_sequences"}, MESSAGES: {"response_format", "parallel_tool_calls"}, RESPONSES: {"response_format"}}
        for path in (CHAT, RAW, MESSAGES, RESPONSES):
            read.clear()
            with self.subTest(path=path), mock.patch.object(serve.handler, "json", reader):
                self.assertEqual(self.post(path)[0], 200)
                self.assertGreater(len(read), 10)
                fields = {key: 1 for key in read if not key.startswith("_")}
                self.assertEqual(set(unknown_fields(path, fields)), unused.get(path, set()))


if __name__ == "__main__":
    unittest.main()
