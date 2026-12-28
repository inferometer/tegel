"""What the server tells the engine about a chat's next prompt: it is how that prompt then begins, for a client that drops the
thinking of earlier replies; nothing is said for one that sends it back, nor while chats take turns or a request is there."""
import http.client
import json
import time
import unittest
from pathlib import Path

from serve import read_ahead
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.tests.test_text_service import TextEngine
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
CALL = "<tool_call>\n<function=look>\n<parameter=path>\na.txt\n</parameter>\n</function>\n</tool_call>"
TOOLS = [{"type": "function", "function": {"name": "look", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]


class AheadEngine(TextEngine):
    info = {"read_ahead": 1, "text_prompt": 1}

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.said = []

    def alive(self):
        return True

    def read_ahead(self, prompt, drop):
        self.said.append((prompt.text, drop))


class ReadAheadTest(unittest.TestCase):
    def setUp(self):
        self.pause, read_ahead.PAUSE_S = read_ahead.PAUSE_S, 0.05
        tok = ByteTokenizer()
        self.engine = AheadEngine(tok, ["long thought\n</think>\n\nAn answer."], max_context=8192)
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)

    def tearDown(self):
        read_ahead.PAUSE_S = self.pause
        self.httpd.shutdown()
        self.httpd.server_close()

    def script(self, text):
        tok = ByteTokenizer()
        self.engine.script = tok.encode(text, parse_special=True) + tok.encode("<|im_end|>", parse_special=True)

    def ask(self, messages, stream=False, **more):
        """The assistant message of the answer."""
        c = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=10)
        try:
            c.request("POST", "/v1/chat/completions", json.dumps({"messages": messages, "stream": stream, **more}), {"Content-Type": "application/json"})
            r = c.getresponse()
            body = r.read().decode()
            self.assertEqual(r.status, 200, body)
            return None if stream else json.loads(body)["choices"][0]["message"]
        finally:
            c.close()

    def wait(self, n):
        until = time.time() + 3
        while len(self.engine.said) < n and time.time() < until:
            time.sleep(0.01)
        time.sleep(0.15)
        self.assertEqual(len(self.engine.said), n)

    def turns(self, back, stream=False, **more):
        """Two turns, the replies sent back as `back` makes them; the messages so far."""
        chat = [{"role": "user", "content": "First question"}]
        for k in range(2):
            reply = self.ask(chat, stream=stream and k == 1, **more) or reply
            chat += [back(reply), {"role": "user", "content": f"Question {k}"}]
        return chat

    @staticmethod
    def bare(reply):
        return {k: v for k, v in reply.items() if k in ("role", "content", "tool_calls") and v}

    def begins(self, chat, **more):
        """The one thing said is how the prompt of `chat` begins."""
        text, drop = self.engine.said[-1]
        self.ask(chat, **more)
        sure = ByteTokenizer().encode(text, parse_special=True)[:-drop]
        prompt = ByteTokenizer().encode(self.engine.seen_text, parse_special=True)
        self.assertEqual(prompt[:len(sure)], sure)
        self.assertIn("An answer.", text)
        self.assertNotIn("long thought", text)
        return len(prompt) - len(sure)

    def test_dropped_thinking(self):
        for stream in (False, True):
            chat = self.turns(self.bare, stream)
            self.wait(1)
            self.assertLess(self.begins(chat), 80)
            self.engine.said.clear()
            self.svc.ahead.begins(None)

    def test_a_call_and_its_result(self):
        self.script("long thought\n</think>\n\nAn answer.\n\n" + CALL)
        chat = [{"role": "user", "content": "First question"}]
        reply = self.ask(chat, tools=TOOLS)
        self.assertTrue(reply.get("tool_calls"))
        result = lambda r: {"role": "tool", "tool_call_id": r["tool_calls"][0]["id"], "content": "the file"}
        chat += [self.bare(reply), result(reply)]
        self.wait(0)                            # one reply says nothing about the client
        reply = self.ask(chat, tools=TOOLS)
        self.wait(1)
        chat += [self.bare(reply), result(reply)]
        self.begins(chat, tools=TOOLS)

    def test_nothing_to_say(self):
        self.turns(lambda r: {k: v for k, v in r.items() if v})        # the thinking comes back
        self.wait(0)
        self.script("An answer without a thought.")
        self.turns(self.bare, chat_template_kwargs={"enable_thinking": False})
        self.wait(0)

    def test_chats_in_turn_and_a_new_request(self):
        chat = self.turns(self.bare)
        self.ask([{"role": "user", "content": "Another chat"}])         # within the pause
        self.wait(0)
        self.ask(chat)                          # back from another chat
        self.wait(0)

    def test_an_engine_without_it(self):
        self.engine.info = {"text_prompt": 1}
        self.turns(self.bare)
        self.wait(0)


if __name__ == "__main__":
    unittest.main()
