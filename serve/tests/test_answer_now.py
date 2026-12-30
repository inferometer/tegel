"""Answer now: a client closes a running reply's thinking by its request id or session."""
from __future__ import annotations

import json
import sys
import threading
import time
import types
import unittest
from unittest import mock
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.benchinfo import about_model, cards, draft_file, drafter_method, model_parts  # noqa: E402
from serve.engine.mock import MockEngine  # noqa: E402
from serve.engine.process_lines import info_facts  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.live import AnswerNowRefused, LiveRequests  # noqa: E402
from serve.service_core import REASONING_CLOSE  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CLOSE = REASONING_CLOSE.split("</think>")[0]          # what the close adds to the reasoning text


def pack(path: str, sections: dict | None = None):
    """A pack of 7000 bytes on disk; a section is its size or its text."""
    sections = sections or {}
    return types.SimpleNamespace(path=path, total_bytes=7000, read=lambda name: sections[name].encode(),
                                 sections={k: (0, v if isinstance(v, int) else len(v), b"") for k, v in sections.items()})


class SlowThinker(MockEngine):
    """Thinks THOUGHT one byte every DELAY s, then answers; a prompt that ends the thinking gets the answer at once, and
    one that carries part of the thinking goes on from there. Like the engine, a set `stop_soon` ends the pass at
    the end of its window (WINDOW tokens, counted from the thinking's start), the window's tokens still coming.
    `thinking` is set once the reply is THINKING_AT tokens into its thinking; `answering` once it writes the answer."""
    THOUGHT = "Weighing the options one by one. " * 60
    ANSWER = "The answer is 4."
    DELAY = 0.001
    THINKING_AT = 8
    WINDOW = 3
    ANSWER_DELAY = 0.0          # a pause per answer byte, to catch a reply while it answers
    hook = None                 # called with each thinking token's position before it is yielded

    def __init__(self, tok, batch: int = 0):
        super().__init__(tok, "x", max_context=1 << 16, batch=batch)
        self.prompts = []
        self.thinking, self.answering = threading.Event(), threading.Event()
        self.soft = threading.local()

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None, stop_soon=None):
        self.soft.ev = stop_soon
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)

    def _run(self, ids, max_new, sampling, cancel, embeddings=None):
        self.prompts.append(list(ids))
        text = self.tok.decode(ids)
        soft = getattr(self.soft, "ev", None)
        done = text.endswith("</think>\n\n")
        mark = self.tok.encode("<think>\n")
        start = max(i + len(mark) for i in range(len(ids) - len(mark) + 1) if ids[i:i + len(mark)] == mark)
        at = len(ids) - start                           # thinking tokens the prompt already carries
        thought = b"" if done else (self.THOUGHT + "</think>\n\n").encode()[at:]
        for k, t in enumerate(list(thought)[:max_new]):
            if cancel.is_set():
                return
            if at + k == self.THINKING_AT:
                self.thinking.set()
            if self.hook is not None:
                self.hook(at + k)
            time.sleep(self.DELAY)
            yield t
            if soft is not None and soft.is_set() and (at + k + 1) % self.WINDOW == 0:
                return
        self.answering.set()
        for t in (self.tok.encode(self.ANSWER) + self.tok.encode("<|im_end|>", parse_special=True))[:max_new]:
            if cancel.is_set():
                return
            time.sleep(self.ANSWER_DELAY)
            yield t


class AnswerNowServer(unittest.TestCase):
    batch = 0

    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = SlowThinker(self.tok, batch=self.batch)
        self.svc = Service(self.engine, self.tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def request(self, path, body=None, headers=None):
        """-> (status, headers, parsed JSON or raw SSE text)."""
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data=data, headers={
            "Content-Type": "application/json", "anthropic-version": "2023-06-01", **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                raw = r.read().decode()
                return r.status, r.headers, json.loads(raw) if not (body or {}).get("stream") else raw
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.headers, json.loads(e.read())

    def answer_now(self, body=None, headers=None):
        code, _, b = self.request("/v1/answer_now", body or {}, headers)
        return code, b

    def chat_body(self, path, stream):
        msgs = [{"role": "user", "content": "2+2?"}]
        if path == "/v1/responses":
            return {"model": "basalt", "input": "2+2?", "max_output_tokens": 20000, "stream": stream}
        body = {"model": "basalt", "messages": msgs, "max_tokens": 20000, "stream": stream}
        if path == "/v1/messages":
            body["thinking"] = {"type": "enabled", "budget_tokens": 4096}
        return body

    def in_background(self, fn):
        out = {}
        th = threading.Thread(target=lambda: out.setdefault("r", fn()), daemon=True)
        th.start()
        return th, out

    @staticmethod
    def texts(path, stream, b):
        """(reasoning, answer) of a reply in any API shape."""
        if stream:
            evs = [json.loads(line[6:]) for line in b.splitlines() if line.startswith("data: {")]
            if path == "/v1/messages":
                d = [e["delta"] for e in evs if e["type"] == "content_block_delta"]
                return "".join(x.get("thinking", "") for x in d), "".join(x.get("text", "") for x in d)
            if path == "/v1/responses":
                return ("".join(e["delta"] for e in evs if e["type"] == "response.reasoning_text.delta"),
                        "".join(e["delta"] for e in evs if e["type"] == "response.output_text.delta"))
            d = [e["choices"][0]["delta"] for e in evs if e.get("choices")]
            return "".join(x.get("reasoning_content") or "" for x in d), "".join(x.get("content") or "" for x in d)
        if path == "/v1/messages":
            return ("".join(c.get("thinking", "") for c in b["content"] if c["type"] == "thinking"),
                    "".join(c.get("text", "") for c in b["content"] if c["type"] == "text"))
        if path == "/v1/responses":
            out = b["output"]
            return ("".join(c["text"] for o in out if o["type"] == "reasoning" for c in o.get("content") or []),
                    "".join(c["text"] for o in out if o["type"] == "message" for c in o["content"]))
        m = b["choices"][0]["message"]
        return m.get("reasoning_content") or "", m.get("content") or ""

    def check_closed(self, path, stream, b, rid=None):
        reasoning, answer = self.texts(path, stream, b)
        self.assertEqual(answer, SlowThinker.ANSWER)
        self.assertTrue(reasoning.endswith(CLOSE), reasoning[-40:])
        thought = reasoning[:-len(CLOSE)]
        self.assertTrue(SlowThinker.THOUGHT.startswith(thought))
        self.assertGreaterEqual(len(thought), SlowThinker.THINKING_AT)
        self.assertLess(len(thought), len(SlowThinker.THOUGHT) // 2)
        self.assertTrue(self.tok.decode(self.engine.prompts[-1]).endswith(thought + REASONING_CLOSE))
        if rid is not None and stream:
            self.assertIn(rid, b)                                   # the response's own id is the request id
        elif rid is not None:
            self.assertEqual(b["id"], rid)

    def test_by_session_every_api(self):
        for path in ("/v1/chat/completions", "/v1/messages", "/v1/responses"):
            for stream in (False, True):
                with self.subTest(path=path, stream=stream):
                    self.engine.thinking.clear()
                    th, out = self.in_background(lambda: self.request(path, self.chat_body(path, stream),
                                                                      {"x-session-id": "s1"}))
                    self.assertTrue(self.engine.thinking.wait(10))
                    code, b = self.answer_now(headers={"x-session-id": "s1"})
                    self.assertEqual((code, b["state"], b["object"]), (200, "thinking", "answer_now"), b)
                    th.join(30)
                    code, headers, reply = out["r"]
                    self.assertEqual(code, 200)
                    self.assertEqual(headers["X-Request-Id"], b["request_id"])
                    self.check_closed(path, stream, reply, b["request_id"])

    def test_by_the_request_id_header_of_a_stream(self):
        for path in ("/v1/chat/completions", "/v1/messages"):
            with self.subTest(path=path):
                self.engine.thinking.clear()
                req = urllib.request.Request(self.base + path, data=json.dumps(self.chat_body(path, True)).encode(),
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=30) as r:
                    rid = r.headers["X-Request-Id"]
                    self.assertTrue(self.engine.thinking.wait(10))
                    code, b = self.answer_now({"request_id": rid})
                    self.assertEqual((code, b["request_id"], b["state"]), (200, rid, "thinking"), b)
                    raw = r.read().decode()
                self.check_closed(path, True, raw, rid)
                self.assertTrue(rid.startswith("chatcmpl-" if "chat" in path else "msg_"))

    def test_by_the_clients_request_id(self):
        self.engine.thinking.clear()
        th, out = self.in_background(lambda: self.request("/v1/chat/completions",
                                                          self.chat_body("/v1/chat/completions", False),
                                                          {"x-client-request-id": "quecto-7"}))
        self.assertTrue(self.engine.thinking.wait(10))
        code, b = self.answer_now({"request_id": "quecto-7"})
        self.assertEqual(code, 200, b)
        th.join(30)
        self.check_closed("/v1/chat/completions", False, out["r"][2], b["request_id"])
        code, b = self.answer_now({"request_id": "quecto-7"})       # afterwards: finished
        self.assertEqual((code, b["error"]["state"], b["error"]["code"]), (409, "finished", "not_thinking"))

    def test_a_delivered_reply_is_finished_before_its_handler_ends(self):
        # The handler closes the live entry only after it has written the reply; a client that asks in between hears
        # "finished", the state the generation left, not the state the reply was in while it was written.
        self.engine.THOUGHT = "Short. "
        with mock.patch.object(self.httpd.router.live, "close"):     # the handler's finally has not run yet
            code, _, _ = self.request("/v1/chat/completions", self.chat_body("/v1/chat/completions", False),
                                      {"x-client-request-id": "late-close"})
            self.assertEqual(code, 200)
            code, b = self.answer_now({"request_id": "late-close"})
        self.assertEqual((code, b["error"]["state"], b["error"]["code"]), (409, "finished", "not_thinking"))

    def test_a_window_that_ends_inside_a_character_goes_on_to_a_clean_point(self):
        """Asked at token 5, the first window ends at byte 8, inside the third character: the reply goes on for one more
        window and closes at byte 12, after the fourth."""
        self.engine.THOUGHT, self.engine.WINDOW = "\u20ac" * 600, 4     # three bytes a character, windows of four
        live = self.httpd.router.live
        self.engine.hook = lambda k: k == 5 and live.answer_now(session="eur")
        code, _, b = self.request("/v1/chat/completions", self.chat_body("/v1/chat/completions", False),
                                  {"x-session-id": "eur"})
        self.assertEqual(code, 200)
        self.assertEqual(self.texts("/v1/chat/completions", False, b), ("\u20ac" * 4 + CLOSE, SlowThinker.ANSWER))
        self.assertEqual(len(self.engine.prompts), 3)
        self.assertTrue(self.tok.decode(self.engine.prompts[-1]).endswith("\u20ac" * 4 + REASONING_CLOSE))

    def test_unasked_reply_is_unchanged(self):
        code, _, b = self.request("/v1/chat/completions", self.chat_body("/v1/chat/completions", False))
        self.assertEqual(code, 200)
        m = b["choices"][0]["message"]
        self.assertEqual((m["reasoning_content"], m["content"]), (SlowThinker.THOUGHT, SlowThinker.ANSWER))
        self.assertEqual(len(self.engine.prompts), 1)

    def test_refusals_name_the_state(self):
        code, b = self.answer_now({"request_id": "chatcmpl-nope"})
        self.assertEqual((code, b["error"]["code"]), (404, "unknown_request"))
        code, b = self.answer_now(headers={"x-session-id": "nobody"})
        self.assertEqual((code, b["error"]["code"]), (404, "unknown_session"))
        code, b = self.answer_now()
        self.assertEqual((code, b["error"]["code"]), (400, "no_target"))
        code, b = self.answer_now({"request_id": 5})
        self.assertEqual(code, 400)
        # already answering
        self.engine.answering.clear()
        self.engine.ANSWER_DELAY = 0.2
        th, out = self.in_background(lambda: self.request("/v1/chat/completions",
                                                          self.chat_body("/v1/chat/completions", False),
                                                          {"x-session-id": "s2"}))
        self.assertTrue(self.engine.answering.wait(30))
        time.sleep(0.3)                                            # the first answer token is out
        code, b = self.answer_now(headers={"x-session-id": "s2"})
        self.assertEqual((code, b["error"]["state"]), (409, "answering"), b)
        self.assertIn("already answering", b["error"]["message"])
        th.join(30)
        self.assertEqual(self.texts("/v1/chat/completions", False, out["r"][2]),
                         (SlowThinker.THOUGHT, SlowThinker.ANSWER))
        # thinking off
        self.engine.ANSWER_DELAY, self.engine.THOUGHT = 0.2, ""
        self.engine.answering.clear()
        body = {**self.chat_body("/v1/chat/completions", False), "reasoning_effort": "none"}
        th, out = self.in_background(lambda: self.request("/v1/chat/completions", body, {"x-session-id": "s3"}))
        self.assertTrue(self.engine.answering.wait(30))
        code, b = self.answer_now(headers={"x-session-id": "s3"})
        self.assertEqual((code, b["error"]["code"]), (409, "not_thinking"), b)
        self.assertIn("thinking off", b["error"]["message"])
        th.join(30)

    def test_benchinfo(self):
        """The document names drafting only when a drafter is loaded, and no paths."""
        self.assertEqual(self.request("/.well-known/benchinfo")[2]["url"], "/benchinfo")
        code, _, doc = self.request("/benchinfo")
        self.assertEqual((code, doc["schema"], doc["runtime"]["context_size"]),
                         (200, "inferometer.benchinfo", self.engine.max_context))
        self.assertNotIn("spec_decoding", doc["engine"])              # the engine has not said
        for facts, args, want in (("spec=2 lookup=0", [], (False, None)), ("spec=2 lookup=3", [], (True, "lookup")),
                                  ("spec=2 lookup=3", ["--mtp", "/a/d.basalt"], (True, "mtp"))):
            self.engine.info = info_facts("INFO " + facts)
            self.engine.spawn = ("basalt", ["--model", "/a/m.basalt", "--kv", "fp4", *args], None, None, None)
            _, _, doc = self.request("/benchinfo")
            self.assertEqual((doc["engine"]["spec_decoding"], doc["engine"].get("spec_method")), want)
            method = want[1] if args else None
            self.assertEqual(self.request("/v1/status")[2]["drafting"]["drafter"], method)
        self.assertNotIn("kv_cache_type", doc["runtime"])             # the flag, not what the engine runs with
        self.assertNotIn("/a/", str(doc))
        self.assertEqual(doc["cache"]["cache_buster"], "nonce")
        self.assertTrue(doc["cache"]["prompt_cache"])
        self.assertEqual(doc["capabilities"]["logprobs"]["semantics"], "raw")

    def test_benchinfo_model(self):
        """The pack's parts, and where the engine says it keeps them."""
        self.svc.about = about_model(pack("/a/Qwen4-35B-A3B-UD-IQ4_XS.basalt", {
            "experts": 1000, "experts.layout": "# experts v5\n0 23 12 0 10\n1 23 12 0 10\n2 13 13 0 10\n", "vision/mmproj": 40}), {
            "name": "wrong", "gguf_kv": {
                "general.architecture": "qwen4exp", "general.name": "Qwen4-35B-A3B", "general.quantized_by": "Unsloth",
                "qwen4exp.context_length": 1048576, "qwen4exp.expert_count": 256},
            "sources": [{"path": "/b/Q-00001-of-00002.gguf", "size": 1210},
                        {"path": "Q-00002-of-00002.gguf", "size": 5000}, {"path": "mtp-Q.gguf", "size": 9},
                        {"path": "mmproj-Q.gguf", "size": 40}],
            "tensors": {"per_layer_token_embd.weight": {"bytes": 5000}, "token_embd.weight": {"bytes": 50},
                        "output.weight": {"bytes": 150}}})
        model = {"served_ids": [self.svc.model], "format": "other", "name": "Qwen4-35B-A3B", "architecture": "qwen4exp",
                 "quantizer": "Unsloth", "context_length": 1048576, "experts_total": 256, "quant": "UD-IQ4_XS",
                 "quant_class": "~4bit", "file_name": "Qwen4-35B-A3B-UD-IQ4_XS.basalt", "file_bytes": 7000, "weight_bytes": 1200,
                 "source": {"file_name": "Q-00001-of-00002.gguf", "weight_bytes": 1210},
                 "parts": {"experts": {"bytes": 1000, "quant": "IQ4_XS"}, "trunk": {"bytes": 200}, "engram": {"bytes": 5000},
                           "vision": {"bytes": 40}}}
        self.engine.info = {}
        self.assertEqual(self.request("/benchinfo")[2]["model"], model)   # an engine that states no places

        class Card:
            def __init__(self, i): self.i = i
            def ok(self): return self.i < 2
            def name(self): return f"Card {self.i}"
            def bus_id(self): return f"0000:0{self.i}:00.0"
            def read(self): return {"mem_total": 8 << 30}

        self.engine.spawn = ("basalt", ["--model", "/a/m", "--prompt-cache", "0", "--vram-reserve-mib", "300"], None, None, None)
        self.engine.info = info_facts("INFO kv=int8 chunk=4096 spec=2 rounding=prompt-attention,row-inputs gpus=00000000:01:00.0 experts_vram_bytes=300 "
                                      "experts_ram_bytes=1000 experts_file_bytes=0 trunk_host_bytes=50")
        cards.cache_clear()
        self.addCleanup(cards.cache_clear)
        with mock.patch("serve.benchinfo.gpu_reader", Card):
            _, _, doc = self.request("/benchinfo")
            self.engine.asleep = True
            _, _, asleep = self.request("/benchinfo")
        self.assertEqual(asleep["model"]["parts"], model["parts"])
        self.assertNotIn("used", asleep["runtime"]["devices"][1])
        parts = doc["model"]["parts"]
        self.assertEqual(parts["experts"], {"bytes": 1000, "quant": "IQ4_XS", "vram_bytes": 300, "ram_bytes": 1000, "disk_bytes": 0})
        self.assertEqual(parts["trunk"], {"bytes": 200, "vram_bytes": 150, "ram_bytes": 0, "disk_bytes": 50})
        self.assertEqual(parts["engram"], {"bytes": 5000, "vram_bytes": 0, "ram_bytes": 0, "disk_bytes": 5000})
        self.assertEqual(doc["runtime"]["devices"], [{"vendor": "nvidia", "name": "Card 0", "vram_mb": 8192, "used": False},
                                                     {"vendor": "nvidia", "name": "Card 1", "vram_mb": 8192, "used": True}])
        self.assertEqual(doc["runtime"]["settings"], {"kv": "int8", "chunk": 4096, "spec": 2, "rounding": "prompt-attention,row-inputs",
                                                      "vram-reserve-mib": 300, "prompt-cache": 0})
        self.assertEqual((doc["engine"]["spec_decoding"], doc["cache"]["prompt_cache"]), (False, False))
        self.assertNotIn("/a/", str(doc))
        self.assertNotIn("/b/", str(doc))

    def test_quant_classes(self):
        for name, quant, bucket in (("M-UD-Q4_K_XL-q8dense.basalt", "UD-Q4_K_XL", "~4bit"),
                                    ("M GSQ-RCO-IQ3_XXS", "GSQ-RCO-IQ3_XXS", "~3bit"), ("M-Q8_0.basalt", "Q8_0", "q8"),
                                    ("M-BF16.basalt", "BF16", "bf16"), ("M-NVFP4.basalt", "NVFP4", "~4bit"),
                                    ("M-IQ1_S.basalt", "IQ1_S", "≤2bit")):
            about = about_model(pack("/a/" + name), {})
            self.assertEqual((about["quant"], about["quant_class"]), (quant, bucket))
        self.assertEqual(about_model(pack("/a/model.basalt"), {}), {"file_name": "model.basalt", "file_bytes": 7000})

    def test_benchinfo_draft_part(self):
        mf = pack("/a/d", {"mtp/experts": 500, "mtp/experts.layout": "0 13 13 0 10\n"})
        meta = {"mtp": {"layers": [4]}, "tensors": {"blk.4.a": {"bytes": 30}, "blk.40.a": {"bytes": 7}}}
        self.assertEqual(model_parts(mf, meta), {"draft": {"bytes": 530, "quant": "Q5_K"}, "trunk": {"bytes": 7}})
        # a pack that says how many layers the drafter has, under names of its own
        meta = {"mtp": {"layers": 1}, "tensors": {"mtp.fc.weight": {"bytes": 5}, "dspark.a": {"bytes": 6}, "blk.1.a": {"bytes": 7},
                                                  "v.patch_embd.weight": {"bytes": 3}}}
        self.assertEqual(model_parts(pack("/a/m", {}), meta), {"draft": {"bytes": 11}, "vision": {"bytes": 3}, "trunk": {"bytes": 7}})
        # a block drafter as a pack of its own, which is not the model's draft layer
        block = pack("/a/b", {"dflash2": 400, "meta": "{}"})
        self.assertEqual(model_parts(block, {}), {"draft": {"bytes": 400}})
        draft_file.cache_clear()
        self.addCleanup(draft_file.cache_clear)
        with mock.patch("serve.benchinfo.ModelFile", lambda _path: block):
            self.assertEqual(draft_file("/a/b"), (7000, {"bytes": 400}, "dflash2"))
            self.assertEqual(drafter_method(["--mtp", "/a/b"], {"spec": 8}), "dflash2")
            self.assertIsNone(drafter_method(["--mtp", "/a/b"], {"spec": 1}))
        # a record that is not as expected costs the description, not the start
        self.assertEqual(about_model(pack("/a/m"), {"tensors": {"a": 5}}), {"file_name": "m", "file_bytes": 7000})

    def test_capabilities_in_props(self):
        """/props names Basalt and what it offers in one added key; llama.cpp's own fields stay as they were."""
        code, _, props = self.request("/props")
        self.assertEqual(code, 200)
        self.assertEqual(props["basalt"], {"version": None, "capabilities": ["answer_now", "logprobs", "documents"]})
        self.assertEqual(set(props), {"default_generation_settings", "total_slots", "model_alias", "chat_template",
                                      "modalities", "models_autoload", "is_sleeping", "chat_template_caps", "basalt"})
        self.svc.build = {"version": "0.4.0", "commit": "4503d9a78a"}    # the binary's --version, read once at start
        _, _, props = self.request("/props")
        self.assertEqual((props["build_info"], props["basalt"]["version"]), ("tegel 0.4.0", "0.4.0"))
        # "video" while the encoder reads video, and not when it found no FFmpeg
        base = ["answer_now", "logprobs", "documents"]
        for state, caps in (("on FFmpeg 8 (test)", base + ["video"]), ("off no FFmpeg libraries found", base)):
            self.svc.vision = type("V", (), {"video_state": lambda _self, s=state: s})()
            _, _, props = self.request("/props")
            self.assertEqual(props["basalt"]["capabilities"], caps, state)
            self.assertEqual(props["modalities"]["video"], len(caps) == len(base) + 1)
        self.svc.vision = None


class AnswerNowBatchSlots(AnswerNowServer):
    """The same over concurrent slots: one reply closes its thinking, the other runs on untouched."""
    batch = 2

    def test_only_the_named_request_closes(self):
        self.engine.thinking.clear()
        path = "/v1/chat/completions"
        a, out_a = self.in_background(lambda: self.request(path, self.chat_body(path, False), {"x-session-id": "a"}))
        b, out_b = self.in_background(lambda: self.request(path, self.chat_body(path, False), {"x-session-id": "b"}))
        self.assertTrue(self.engine.thinking.wait(10))
        time.sleep(0.05)
        code, r = self.answer_now(headers={"x-session-id": "a"})
        self.assertEqual(code, 200, r)
        a.join(30)
        b.join(30)
        reasoning, answer = self.texts(path, False, out_a["r"][2])
        self.assertTrue(reasoning.endswith(CLOSE))
        self.assertEqual(self.texts(path, False, out_b["r"][2]), (SlowThinker.THOUGHT, SlowThinker.ANSWER))
        self.assertGreaterEqual(self.engine.peak, 2)


class LiveRegistry(unittest.TestCase):
    def test_a_queued_request_takes_it_and_the_newest_of_a_session_is_named(self):
        live = LiveRequests()
        old = live.open("chatcmpl-1", "s")
        new = live.open("chatcmpl-2", "s")
        self.assertEqual(live.answer_now(session="s"), {"object": "answer_now", "request_id": "chatcmpl-2",
                                                        "state": "queued"})
        self.assertTrue(new.answer_now.is_set())
        self.assertFalse(old.answer_now.is_set())

    def test_finished_ids_are_remembered_and_bounded(self):
        from serve import live as live_module
        live = LiveRequests()
        for k in range(live_module.FINISHED_KEPT + 5):
            live.close(live.open(f"r{k}"))
        with self.assertRaises(AnswerNowRefused) as e:
            live.answer_now("r0")
        self.assertEqual(e.exception.status, 404)
        with self.assertRaises(AnswerNowRefused) as e:
            live.answer_now(f"r{live_module.FINISHED_KEPT}")
        self.assertEqual((e.exception.status, e.exception.state), (409, "finished"))
        self.assertEqual(live.live, {})


class Inkling2AnswerNow(unittest.TestCase):
    """On Inkling 2 (thinks_in_blocks), parser.state starts in "between": /v1/answer_now during the opening header
    must see "thinking" (200), not a spurious 409 "answering", while after answer text it returns 409 "answering"."""

    def test_between_before_answer_accepts_answer_now_and_after_answer_refuses(self):
        from serve.models.inkling2 import END, END_TURN, HEADER, OWN_TOKENS, TEXT, THINK, Inkling2

        FIXTURES = Path(__file__).resolve().parent / "fixtures"
        OFFICIAL = (FIXTURES / "inkling2_chat_template.jinja").read_text(encoding="utf-8")

        class InkTok(ByteTokenizer):
            SPECIALS = list(OWN_TOKENS)

        tok = InkTok()
        dialect = Inkling2()
        at_header, proceed = threading.Event(), threading.Event()
        at_after_content, proceed_end = threading.Event(), threading.Event()
        mode = {"phase": "header"}

        class InkEngine(MockEngine):
            def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
                prompt = self.tok.decode(ids)
                if prompt.endswith(END + HEADER) and THINK in prompt:
                    # the wrap opened the model turn: the answer block follows the header already in the prompt
                    seq = self.tok.encode(TEXT + "4." + END + END_TURN, parse_special=True)
                    for t in seq[:max_new]:
                        if cancel.is_set():
                            return
                        yield t
                    return
                if prompt.endswith(END) and THINK in prompt:
                    seq = self.tok.encode(HEADER + TEXT + "4." + END + END_TURN, parse_special=True)
                    for t in seq[:max_new]:
                        if cancel.is_set():
                            return
                        yield t
                    return
                if mode["phase"] == "header":
                    # Pause right after <|message_model|> while parser.state is still "between"
                    yield self.tok.encode(HEADER, parse_special=True)[0]
                    at_header.set()
                    proceed.wait(10)
                    rest = self.tok.encode(THINK + ("thinking " * 40) + END + HEADER + TEXT + "4." + END + END_TURN,
                                           parse_special=True)
                    for t in rest[:max_new - 1]:
                        if cancel.is_set():
                            return
                        time.sleep(0.001)
                        yield t
                else:
                    # Emit content block and pause in "between" AFTER content was emitted
                    for t in self.tok.encode(HEADER + TEXT + "Done." + END, parse_special=True):
                        yield t
                    at_after_content.set()
                    proceed_end.wait(10)
                    yield self.tok.encode(END_TURN, parse_special=True)[0]

        eng = InkEngine(tok, "x", max_context=1 << 16)
        svc = Service(eng, tok, dialect.template(OFFICIAL), dialect=dialect, model_name="ink")
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            def post(path, body, headers=None):
                req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json", **(headers or {})})
                try:
                    with urllib.request.urlopen(req, timeout=30) as r:
                        return r.status, json.loads(r.read())
                except urllib.error.HTTPError as e:
                    with e:
                        return e.code, json.loads(e.read())

            # 1) Calling /v1/answer_now right after <|message_model|> ("between", before any answer) -> 200 thinking
            out = {}
            th = threading.Thread(target=lambda: out.setdefault("r", post("/v1/chat/completions", {
                "model": "ink", "messages": [{"role": "user", "content": "2+2?"}], "max_tokens": 500},
                {"x-session-id": "ink1"})), daemon=True)
            th.start()
            self.assertTrue(at_header.wait(10))
            time.sleep(0.05)  # let Service.run process HEADER token and update live.state
            code, b = post("/v1/answer_now", {}, {"x-session-id": "ink1"})
            self.assertEqual((code, b.get("state")), (200, "thinking"), b)
            proceed.set()
            th.join(30)
            self.assertEqual(out["r"][0], 200, out["r"])
            self.assertEqual(out["r"][1]["choices"][0]["message"]["content"], "4.")

            # 2) Calling /v1/answer_now in "between" AFTER content block closed -> 409 answering
            mode["phase"] = "after_content"
            out2 = {}
            th2 = threading.Thread(target=lambda: out2.setdefault("r", post("/v1/chat/completions", {
                "model": "ink", "messages": [{"role": "user", "content": "2+2?"}], "max_tokens": 500},
                {"x-session-id": "ink2"})), daemon=True)
            th2.start()
            self.assertTrue(at_after_content.wait(10))
            time.sleep(0.05)
            code2, b2 = post("/v1/answer_now", {}, {"x-session-id": "ink2"})
            self.assertEqual((code2, b2["error"]["state"]), (409, "answering"), b2)
            proceed_end.set()
            th2.join(30)
            self.assertEqual(out2["r"][0], 200)
        finally:
            proceed.set()
            proceed_end.set()
            httpd.shutdown()
            httpd.server_close()



class AnswerNowRawCompletion(unittest.TestCase):
    """A raw completion has no thinking to close: once its reply is out, answer now refuses it as finished."""

    def test_a_delivered_completion_is_finished_before_its_handler_ends(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "hello"), tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"

        def post(path, body, headers=None):
            req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json", **(headers or {})})
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    return r.status, json.loads(r.read())
            except urllib.error.HTTPError as e:
                with e:
                    return e.code, json.loads(e.read())

        try:
            with mock.patch.object(httpd.router.live, "close"):     # the handler's finally has not run yet
                code, _ = post("/v1/completions", {"model": "basalt", "prompt": "hi", "max_tokens": 5},
                               {"x-client-request-id": "raw-1"})
                self.assertEqual(code, 200)
                code, b = post("/v1/answer_now", {"request_id": "raw-1"})
            self.assertEqual(code, 409, b)
            self.assertEqual((b["error"]["state"], b["error"]["code"]), ("finished", "not_thinking"))
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
