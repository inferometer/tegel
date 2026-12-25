"""The thinking closes after exactly its budget, however late the engine hears of it: the engine gets the budget as a limit
that holds while the thinking is open."""
import http.client
import json
import unittest
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.models.mistral5 import EOS, Mistral5
from serve.prompt import CTX_SLACK, LIMIT_KEY, PromptText, after_tokens
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
CTX = 2048


class Tok(ByteTokenizer):
    SPECIALS = [*ByteTokenizer.SPECIALS, "<think>", "</think>", EOS, "[INST]", "[/INST]", "[THINK]", "[/THINK]", "[TOOL_CALLS]",
                "[ARGS]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]"]


class Ahead(MockEngine):
    """Writes `reply` on from what the prompt holds of it, and `late` more tokens after `stop_soon`. With `takes_limit` it ends
    a pass as the engine does (OpenLimit in reply_rows.hpp)."""
    takes_text = True

    def __init__(self, tok, reply, end, late, takes_limit):
        super().__init__(tok, "x", max_context=CTX)
        self.reply, self.end, self.late, self.takes_limit = tok.encode(reply, parse_special=True), end, late, takes_limit
        self.passes, self.wrote = [], []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None, stop_soon=None):
        limit, close, start = (sampling or {}).get(LIMIT_KEY, (0, -1, -1))
        if isinstance(ids, PromptText):
            n = len(ids.ids())
            ids.set_counted(n, min(max_new, CTX - CTX_SLACK - n) if ids.clip else max_new)
            max_new = ids.max_new
            yield None
            limit = min(limit, ids.limit or limit)
            ids = ids.ids()
        self.passes.append(list(ids))
        text = self.reply if len(self.passes) == 1 else self.tok.encode("It is 4.")
        left = self.late
        self.wrote.append(0)
        for t in [*text, *self.tok.encode(self.end, parse_special=True)]:
            if cancel.is_set() or self.wrote[-1] >= (min(limit, max_new) if limit else max_new):
                return
            if self.wrote[-1] == 0 and start not in (-1, t) or t == close:
                limit = 0
            self.wrote[-1] += 1
            yield t
            if stop_soon is not None and stop_soon.is_set():
                if left == 0:
                    return
                left -= 1


class ExactBudget(unittest.TestCase):
    def ask(self, model, reply, late=0, takes_limit=True, **body):
        tok = Tok()
        if model == "mistral5":
            dialect = Mistral5()
            engine = Ahead(tok, reply, EOS, late, takes_limit)
            svc = Service(engine, tok, dialect.template(""), dialect=dialect)
        else:
            engine = Ahead(tok, reply, "<|im_end|>", late, takes_limit)
            svc = Service(engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        try:
            c = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=20)
            c.request("POST", "/v1/chat/completions", json.dumps(
                {"model": "x", "messages": [{"role": "user", "content": "2+2?"}], **body}), {"Content-Type": "application/json"})
            r = c.getresponse()
            out = json.loads(r.read())
            c.close()
        finally:
            httpd.shutdown()
            httpd.server_close()
        self.assertEqual(r.status, 200, out)
        return engine, out["choices"][0]["message"], svc

    LONG = "Weighing each option in turn. " * 100

    def test_the_continuation_has_the_same_prompt_every_time(self):
        for model, open_, body, budget in (("mistral5", "[THINK]", {"max_tokens": 256}, 128),
                                           ("mistral5", "[THINK]", {"max_tokens": 700, "reasoning_budget_tokens": 90}, 90),
                                           ("mistral5", "[THINK]", {}, None),
                                           ("qwen", "", {"reasoning_budget_tokens": 90}, 90),
                                           ("qwen", "", {}, None)):
            with self.subTest(model=model, body=body):
                seen = set()
                for late in range(4):
                    engine, msg, svc = self.ask(model, open_ + self.LONG, late, **body)
                    self.assertEqual(msg["content"], "It is 4.")
                    first = len(engine.passes[0])
                    if budget is None:          # the room the prompt leaves settles it
                        budget = svc.answer_budget({}, CTX - CTX_SLACK - first, None, log=False)
                    self.assertEqual(engine.wrote[0], budget)
                    self.assertEqual(len(engine.passes), 2, "one pass closes the thinking and answers")
                    seen.add(tuple(engine.passes[1]))
                self.assertEqual(len(seen), 1)

    def test_an_engine_without_the_limit_stops_at_its_own_pace(self):
        self.assertEqual({self.ask("mistral5", "[THINK]" + self.LONG, late, False, max_tokens=256)[0].wrote[0]
                          for late in range(4)}, {128, 129, 130, 131})

    def test_a_reply_that_keeps_to_the_budget_is_one_pass(self):
        answer = "It is four. " * 30
        for model, reply, body in (("mistral5", "[THINK]Easy.[/THINK]" + answer, {"max_tokens": 700, "reasoning_budget_tokens": 90}),
                                   ("mistral5", answer, {"max_tokens": 700, "reasoning_budget_tokens": 90}),
                                   ("mistral5", "[THINK]" + "a" * 88 + "[/THINK]" + answer, {"max_tokens": 700, "reasoning_budget_tokens": 90}),
                                   ("qwen", "Easy.\n</think>\n\n" + answer * 4, {})):
            with self.subTest(model=model, reply=reply[:12]):
                engine, msg, _ = self.ask(model, reply, **body)
                self.assertEqual(len(engine.passes), 1)
                self.assertEqual(msg["content"].strip(), (answer * (4 if model == "qwen" else 1)).strip())

    def test_a_run_that_goes_on_keeps_the_rest_of_the_limit(self):
        self.assertEqual(after_tokens({LIMIT_KEY: (9, 5, 4)}, []), {LIMIT_KEY: (9, 5, 4)})
        self.assertEqual(after_tokens({LIMIT_KEY: (9, 5, 4)}, [4, 1]), {LIMIT_KEY: (7, 5, -1)})
        self.assertEqual(after_tokens({LIMIT_KEY: (9, 5, 4)}, [1, 1]), {})
        self.assertEqual(after_tokens({LIMIT_KEY: (9, 5, -1), "seed": 1}, [1, 5]), {"seed": 1})


if __name__ == "__main__":
    unittest.main()
