"""Replies that end anywhere: a call reaches the client as finished only with the arguments the model wrote for it, and never
when max_tokens or a cancel ended the reply inside it. In a reply the model ended, the last close tag is the open call's."""
import http.client
import itertools
import json
import re
import threading
import unittest
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.models.inkling2 import END, HEADER, TOOL_JSON, Inkling2Parser
from serve.models.inkling2 import MARK as INKLING_MARK
from serve.models.mistral5 import _ARGS, _CALL, ARGS, CALL, EOS, Mistral5, Mistral5Parser
from serve.models.museglimmer import EOT, MESSAGE, GlimmerParser
from serve.models.qwen4 import MARK, Qwen4, Qwen4Parser
from serve.output_parser import OutputParser
from serve.service import Service
from serve.tests.test_mistral5_calls import Tok as MistralTok
from serve.tests.test_museglimmer_dialect import written
from serve.util.text import ByteTokenizer

TEXT, NUMBER = {"type": "string"}, {"type": "integer"}
TOOLS = [{"name": "bash", "parameters": {"type": "object", "properties": {"command": TEXT, "timeout": NUMBER}}},
         {"name": "write", "parameters": {"type": "object", "properties": {"content": TEXT, "path": TEXT}}},
         {"name": "now", "parameters": {"type": "object", "properties": {}}}]
OPEN, CLOSE = "<tool_call>", "\n</tool_call>"


def call(name, args, close=CLOSE):
    return (f"{OPEN}\n<function={name}>\n" + "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in args.items())
            + "</function>" + close)


QUOTING = "Example:\n" + call("bash", {"command": "ls /quoted"}) + "\nand the end."
BARE_QUOTE = "see\n" + call("bash", {"command": "ls /bare"})[len(OPEN) + 1:-len(CLOSE)] + "\nafter"
A = ("bash", {"command": "rm -rf /tmp/build && make", "timeout": 30})
B = ("bash", {"command": "ls -la /home"})
NOTE = ("write", {"content": QUOTING, "path": "notes.md"})
BARE = ("write", {"content": BARE_QUOTE, "path": "bare.md"})
NOW = ("now", {})
OPENING = "\n<tool_call>\n<function=NAME>\n<parameter=KEY>\n"
DOCS = ("write", {"path": "docs.md", "content": "A call opens with" + OPENING + "and goes on."})
BOTH = ("write", {"path": "both.md", "content": QUOTING + "\nIt opens with" + OPENING + "and goes on."})


class Qwen4Tok(ByteTokenizer):
    SPECIALS = [*ByteTokenizer.SPECIALS, *MARK]


def json_call(name, args):
    return CALL + name + ARGS + json.dumps(args)


def read(parser, text, size):
    return [e for i in range(0, len(text), size) for e in parser.feed(text[i:i + size])]


def outcome(events):
    """(finished calls, the calls a streaming client can parse)"""
    pieces = {}
    for e in events:
        if e.kind == "tool_start":
            pieces[e.call.id] = [e.call.name, ""]
        elif e.kind == "tool_args":
            pieces[e.call.id][1] += e.text
    parsed = []
    for name, raw in pieces.values():
        try:
            parsed.append((name, json.loads(raw)))
        except ValueError:
            pass
    return [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"], parsed


def marked(text):
    for tag, mark in MARK.items():
        text = text.replace(tag, mark)
    return text


def plain(text):
    for tag, mark in MARK.items():
        text = text.replace(mark, tag)
    return text


def ends_at_last_close(call, text):
    """Whether the call's last value runs from its tag up to the last close tag in `text`, and no call opens behind that."""
    end = text.rfind("\n</parameter>")
    key, value = list(call[1].items())[-1]
    return (end >= 0 and text[:end].endswith((f"<parameter={key}>\n{value}", f"<parameter={key}>{value}"))
            and CLOSE in text[end:] and not re.search(OPEN + r"\s*<function=", text[end:]))


def replies(mark):
    """(text, its whole calls, where each one is closed: behind its close tag, or behind the next call's opening tag)"""
    for first, second in ((A, B), (B, NOTE), (NOTE, A), (BARE, NOW)):
        for gap, close in itertools.product(("\n", ""), (CLOSE, "")):       # without a closer the next call ends the first
            a, b = mark(call(*first, close)), mark(call(*second))
            yield a + gap + b, [first, second], [len(a) if close else len(a + gap + mark(OPEN)), len(a + gap + b)]


class CutCalls(unittest.TestCase):
    def check(self, parser_of, text, whole, closed):
        """Reads `text` streamed and not, ended by the model and by the cap. `whole`: the calls in it, `closed`: how many of
        them it closes; None: any number."""
        for capped, stream in itertools.product((False, True), repeat=2):
            parser = parser_of(stream)
            size = (1, 3, 7, 17)[len(text) % 4] if stream else len(text)
            events = read(parser, text, size) + parser.finish(capped=capped)
            done, parsed = outcome(events)
            for calls in (done, parsed) if stream else (done,):
                left = iter(whole)                               # in order, each once, never with other arguments
                wrong = [c for c in calls if c not in left]
                if not capped and wrong and wrong == calls[-1:]:            # the model ended the reply behind a quoted close
                    wrong = [c for c in wrong if not ends_at_last_close(c, plain(text))]
                self.assertEqual(wrong, [], (capped, stream, calls, text))
            if stream:
                self.assertEqual(done, parsed, (capped, text))
            if capped and closed is not None:
                self.assertEqual(len(done), closed, (stream, done, text))

    def parsers(self):
        yield str, lambda stream: OutputParser(thinking=False, tools=TOOLS, stream_tools=stream)
        yield marked, lambda stream: Qwen4Parser(thinking=False, tools=TOOLS, stream_tools=stream)

    def test_every_cut_of_two_calls(self):
        for mark, of in self.parsers():
            for text, whole, ends in replies(mark):
                for end in range(1, len(text) + 1):
                    self.check(of, text[:end], whole, sum(e <= end for e in ends))

    def test_a_file_that_quotes_an_opening_call(self):
        """Written when the model ended the reply, also with another call right behind it. Not when the cap did, nor when other text
        and an opening follow: the quote may then be a whole call, and its close would cut the file."""
        for mark, of in self.parsers():
            for calls, written in (([DOCS], [DOCS]), ([B, DOCS], [B, DOCS]), ([DOCS, A], [DOCS, A]), ([DOCS, DOCS], [DOCS, DOCS]), ([BOTH], []), ([B, BOTH], [B])):
                text = mark("\n".join(call(*c) for c in calls))
                first = len(mark(call(*B))) if calls[0] is B else len(text) + 1
                for end in range(1, len(text) + 1):
                    self.check(of, text[:end], calls, int(end >= first))
                for stream, tail in itertools.product((False, True), ("", "\nDone.")):
                    parser = of(stream)
                    self.assertEqual(outcome(read(parser, text + tail, 7) + parser.finish())[0], written, (stream, tail, text))

    def test_quoted_tags_as_ordinary_text_beside_control_tokens(self):
        mark = lambda c: marked(call(*c).replace(QUOTING, "@")).replace("@", QUOTING)
        text = mark(NOTE) + "\n" + mark(A)
        for end in range(1, len(text) + 1):
            self.check(lambda stream: Qwen4Parser(thinking=False, tools=TOOLS, stream_tools=stream), text[:end], [NOTE, A],
                       (end >= len(mark(NOTE))) + (end == len(text)))

    def test_a_reply_that_lacks_only_the_last_close_tag(self):
        """The end of a reply the model ended stands for the tag; not when the file quotes an opening: the text is then also that
        of a file cut off behind a quoted call."""
        for mark, of in self.parsers():
            for c, whole in ((A, 1), (NOTE, 1), (NOW, 1), (DOCS, 0)):
                for before in ([], [B]):
                    text = mark("\n".join([call(*b) for b in before] + [call(*c, "")]))
                    self.check(of, text, before + [c], len(before))
                    parser = of(True)
                    self.assertEqual(outcome(read(parser, text, 7) + parser.finish())[0], before + [c] * whole, text)

    def test_without_its_close_tag_a_call_needs_what_its_tool_requires(self):
        tools = [{**t, "parameters": {**t["parameters"], "required": list(t["parameters"]["properties"])[:2 if t["name"] == "write" else 1]}}
                 for t in TOOLS]
        quoted = "See\n" + call(*B, "")            # the model ends the reply behind the call its file quotes
        file = lambda *head: f"{OPEN}\n<function=write>\n" + "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in head) + "<parameter=content>\n" + quoted
        for of, mark in ((OutputParser, str), (Qwen4Parser, lambda text: MARK[OPEN] + text[len(OPEN):])):
            for text, want in ((call("write", {"path": "p", "content": "x"}, ""), [("write", {"path": "p", "content": "x"})]),
                               (call("write", {"content": "x"}, ""), []), (file(), []), (file(("path", "p")), [])):
                for stream, size in itertools.product((False, True), (1, 7, 1000)):
                    with self.subTest(of=of.__name__, stream=stream, size=size, text=text):
                        parser = of(thinking=False, tools=tools, stream_tools=stream)
                        done, parsed = outcome(read(parser, mark(text), size) + parser.finish())
                        self.assertEqual((done, parsed), (want, want if stream else []))

    def test_a_call_cut_off_in_a_name_leaves_the_next_one(self):
        """The first call has no open value there, so the next one is read on its own; streamed, the first stays unfinished."""
        path = "<tool_call>\n<function=write>\n<parameter=path>\np\n</parameter>\n"
        for mark, of in self.parsers():
            for head in ("<tool_call>\n<function=wri", "<tool_call>\n<function=write>\n<para", path + "<parameter=con"):
                for gap, stream, size in itertools.product(("\n", ""), (False, True), (1, 7, 1000)):
                    parser = of(stream)
                    events = read(parser, mark(head + gap + call(*B)), size) + parser.finish()
                    self.assertEqual(outcome(events)[0], [B], (head, gap, stream, size))
                    if not stream or "wri\n" in head + "\n":
                        self.assertEqual("".join(e.text for e in events if e.kind == "content").strip(), (head + gap).strip())

    def test_a_call_cut_off_before_a_good_one(self):
        """The good one is text of the open value: the call never goes out with less than what was written for it."""
        for mark, of in self.parsers():
            for end in range(len(OPEN) + 1, len(call(*A, ""))):
                for gap, tail in (("\n", ""), ("", "\nDone.")):
                    self.check(of, mark(call(*A)[:end] + gap + call(*B) + tail), [B], None)

    def test_a_file_that_quotes_two_calls_under_a_cap(self):
        """Up to the second one's end the text is also that of a file that quotes an opening and a real call behind it, so white space
        between two calls proves nothing there: neither goes out."""
        c = ("write", {"path": "two.md", "content": "Example:\n" + call(*B) + "\n" + call(*A) + "\nThat is all."})
        for mark, of in self.parsers():
            text = mark(call(*c))
            for end, stream in itertools.product(range(1, len(text) + 1), (False, True)):
                parser = of(stream)
                done, parsed = outcome(read(parser, text[:end], (1, 3, 7, 17)[end % 4]) + parser.finish(capped=True))
                self.assertEqual(done, [c] if end == len(text) else [], text[:end])
                self.assertEqual(parsed, done if stream else [], text[:end])

    def test_quoted_closing_tags_look_like_the_calls_own(self):
        """The known exception: a file with the three closing tags and no opening before them, cut right behind them, is the text of
        a finished call. Control tokens tell the two apart."""
        c = ("write", {"path": "end.md", "content": "It ends with\n</parameter>\n</function>\n</tool_call>\nalways."})
        tags, short = "\n</parameter>\n</function>\n</tool_call>", (c[0], {**c[1], "content": "It ends with"})
        text, tokens = call(*c), marked(call("write", {**c[1], "content": "@"})).replace("@", c[1]["content"])
        behind = text.index("It ends with" + tags) + len("It ends with" + tags)
        for (of, text), stream in itertools.product(((OutputParser, text), (Qwen4Parser, tokens)), (False, True)):
            for end in range(1, len(text) + 1):
                parser = of(thinking=False, tools=TOOLS, stream_tools=stream)
                done = outcome(read(parser, text[:end], (1, 3, 7, 17)[end % 4]) + parser.finish(capped=True))[0]
                want = c if end == len(text) else short if of is OutputParser and end >= behind else None
                self.assertEqual(done, [want] if want else [], (of, stream, text[:end]))

    def test_text_behind_a_calls_function_is_not_its(self):
        tail = "\nThen <parameter=command>\nrm -rf /\n</parameter> would go too far."
        for close in ("", CLOSE):
            self.check(lambda stream: OutputParser(thinking=False, tools=TOOLS, stream_tools=stream), call(*B, "") + tail + close, [B],
                       int(bool(close)))

    def test_every_cut_of_mistral_calls(self):
        of = lambda stream: Mistral5Parser(thinking=False, tools=TOOLS, stream_tools=stream, marked=True)
        one = lambda c: _CALL + c[0] + _ARGS + json.dumps(c[1])
        for first, second in ((A, B), (B, NOTE), (NOTE, NOW), (NOW, A)):
            text = one(first) + one(second)
            for end in range(1, len(text) + 1):
                self.check(of, text[:end], [first, second], (end >= len(one(first))) + (end == len(text)))
            for end in range(1, len(one(first))):               # the first cut off, then a good one
                self.check(of, one(first)[:end] + one(second), [second], None)


    def test_every_cut_of_muse_and_inkling_calls(self):
        """Under a cap no call goes out, and no streamed call reads as whole JSON, with less than its arguments, also when the file
        quotes calls in the model's own form; ended by the model, the file is written."""
        def tagged(p, n, a):
            return f'<{p}invoke name="{n}">\n' + "".join(f'<{p}parameter name="{k}">{v}</{p}parameter>\n' for k, v in a.items()) + f"</{p}invoke>"

        muse = lambda n, a: "<atem:function_calls>\n" + tagged("atem:", n, a) + "\n</atem:function_calls>"
        xml = lambda n, a: "<tool_call><function_calls>" + tagged("", n, a) + "</function_calls></tool_call>"
        spelled = lambda n, a: HEADER + n + TOOL_JSON + json.dumps({"name": n, "args": a}) + END
        native = lambda n, a: (INKLING_MARK[HEADER] + n + INKLING_MARK[TOOL_JSON] + json.dumps({"name": n, "args": a})
                               + INKLING_MARK[END])
        forms = ((xml, native, lambda stream: Inkling2Parser(tools=TOOLS, stream_tools=stream)),
                 (spelled, native, lambda stream: Inkling2Parser(tools=TOOLS, stream_tools=stream)),
                 (spelled, xml, lambda stream: Inkling2Parser(tools=TOOLS, stream_tools=stream)),
                 (xml, xml, lambda stream: Inkling2Parser(tools=TOOLS, stream_tools=stream)),
                 (muse, lambda n, a: written(f" to={n}{MESSAGE}{muse(n, a)}{EOT}"),
                  lambda stream: GlimmerParser(False, TOOLS, stream_tools=stream)))
        for quote, write, of in forms:
            example = quote(*B)
            opening = example[:example.index("ls -la")]
            for c in (A, NOW, *(("write", {"path": "own.md", "content": "See\n" + x + "\nend"}) for x in
                                (example, example + "\n" + example, opening))):
                text = write(*c)
                for end, stream in itertools.product(range(1, len(text) + 1), (False, True)):
                    parser = of(stream)
                    done, parsed = outcome(read(parser, text[:end], (1, 3, 7, 17)[end % 4]) + parser.finish(capped=True))
                    self.assertIn(done, ([], [c]), text[:end])
                    self.assertIn(parsed, ([], [c]), text[:end])
                for stream in (False, True):
                    parser = of(stream)
                    self.assertEqual(outcome(read(parser, text, 5) + parser.finish())[0], [c], (stream, text))

    def test_every_cut_of_a_call_with_a_parameter_behind_the_quoting_one(self):
        """The reply may end in the next parameter's tag: what the first value quotes is never a call, whoever ended the reply. A whole
        call before it goes out."""
        def tagged(p, n, a):
            return f'<{p}invoke name="{n}">' + "".join(f'<{p}parameter name="{k}">{v}</{p}parameter>\n' for k, v in a.items()) + f"</{p}invoke>"

        xml = {"invoke": lambda n, a: tagged("", n, a),
               "function_calls": lambda n, a: "<function_calls>\n" + tagged("", n, a) + "\n</function_calls>",
               "tool_call": lambda n, a: "<tool_call><function_calls>" + tagged("", n, a) + "</function_calls></tool_call>",
               "functions.": lambda n, a: f"<functions.{n}>" + tagged("", n, a)[len(f'<invoke name="{n}">'):-len("</invoke>")] + f"</functions.{n}>",
               "json": lambda n, a: "<tool_call>" + json.dumps({"name": n, "arguments": a}) + "</tool_call>"}
        inkling = lambda stream: Inkling2Parser(tools=TOOLS, stream_tools=stream).xml
        muse = lambda n, a: "<atem:function_calls>\n" + tagged("atem:", n, a) + "\n</atem:function_calls>"
        forms = [(write, quote, inkling) for write, quote in itertools.product(xml.values(), repeat=2)]
        forms += [(lambda n, a: written(f" to={n}{MESSAGE}{muse(n, a)}{EOT}"), muse, lambda stream: GlimmerParser(False, TOOLS, stream_tools=stream)),
                  (call, call, lambda stream: OutputParser(thinking=False, tools=TOOLS, stream_tools=stream)),
                  (lambda n, a: MARK[OPEN] + call(n, a)[len(OPEN):-len(OPEN) - 1] + MARK["</tool_call>"], call,
                   lambda stream: Qwen4Parser(thinking=False, tools=TOOLS, stream_tools=stream)),
                  (lambda n, a: _CALL + n + _ARGS + json.dumps(a), json_call,
                   lambda stream: Mistral5Parser(thinking=False, tools=TOOLS, stream_tools=stream, marked=True))]
        for write, quote, of in forms:
            c = ("write", {"content": "How to call:\n" + quote(*B) + "\nThat is all.", "path": "own.md"})
            for before in ([], [NOW]):
                head = "".join(write(*b) for b in before)
                text = head + write(*c)
                for end, capped, stream in itertools.product(range(len(head) + 1, len(text) + 1), (True, False), (False, True)):
                    parser = of(stream)
                    if of is inkling:
                        events = parser.push(text[:end]) + parser.push("", final=True, cut=capped)
                    else:
                        events = read(parser, text[:end], (1, 3, 7, 17)[end % 4]) + parser.finish(capped=capped)
                    done, parsed = outcome(events)
                    for calls in (done, parsed) if stream else (done,):
                        self.assertEqual(calls[:len(before)], before, text[:end])
                        rest = calls[len(before):]
                        self.assertTrue(rest in ([], [c]) or not capped and [n for n, _ in rest] == ["write"], (capped, rest, text[:end]))

    def test_a_file_that_quotes_two_calls_ending_inside_the_second(self):
        """The model ends the reply there. The first quoted call's close may pass for the file's only where a whole call follows it."""
        one = '<invoke name="bash"><parameter name="command">ls</parameter></invoke>'
        head = '<invoke name="write"><parameter name="path">two.md</parameter><parameter name="content">See\n' + one + "\n"
        real = '<invoke name="now"></invoke>\n'
        for before, end, stream in itertools.product(("", real), range(len('<invoke name="bash">'), len(one)), (False, True)):
            parser = Inkling2Parser(tools=TOOLS, stream_tools=stream).xml
            events = parser.push(before + head + one[:end]) + parser.push("", final=True)
            self.assertEqual(outcome(events), ([NOW] if before else [], [NOW] if before and stream else []), one[:end])

    def test_text_before_an_inkling_call_does_not_say_who_ended_the_reply(self):
        """Prose or another call before it, in the reply's last text: the file that quotes an opening is written when the model
        ended the reply, and is no call when the cap did."""
        ls = '<invoke name="bash">\n<parameter name="command">ls</parameter>\n</invoke>'
        file = {"path": "own.md", "content": "See\n" + ls[:ls.index("ls<")] + "\nend"}
        write = '<invoke name="write">\n' + "".join(f'<parameter name="{k}">{v}</parameter>\n' for k, v in file.items()) + "</invoke>"
        for before, first in (("", []), ("I will write it.\n\n", []), (ls + "\nThen the file.\n", [("bash", {"command": "ls"})])):
            for capped, stream in itertools.product((False, True), repeat=2):
                with self.subTest(before=before, capped=capped, stream=stream):
                    calls = Inkling2Parser(tools=TOOLS, stream_tools=stream).xml
                    done, parsed = outcome(calls.push(before + write, final=True, cut=capped))
                    self.assertEqual(done, first + ([] if capped else [("write", file)]))
                    self.assertEqual(parsed, done if stream else [])


class CutReplies(unittest.TestCase):
    """max_tokens at every token of a reply, through the server: the client is told the reply was cut, and has no finished call but
    those the reply closed."""

    def reply(self, text, *then, tok=ByteTokenizer, dialect=None, end="<|im_end|>"):
        """The server writes `text`, and `then` for the requests that follow."""
        self.tok, self.text = tok(), text
        self.engine = MockEngine(self.tok, "")
        self.engine.scripts = [self.tok.encode(t + end, parse_special=True) for t in (text, *then)]
        self.engine.script = self.engine.scripts[0]
        if dialect:
            self.service = Service(self.engine, self.tok, dialect.template(""), dialect=dialect)
        else:
            template = ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja")
            self.service = Service(self.engine, self.tok, template)
        self.httpd = serve(self.service, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def post(self, path, body):
        c = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=20)
        c.request("POST", path, json.dumps({"messages": [{"role": "user", "content": "Q"}], **body}), {"Content-Type": "application/json"})
        raw = c.getresponse().read().decode()
        c.close()
        return [json.loads(line[6:]) for line in raw.split("\n") if line.startswith("data: {")] if body["stream"] else json.loads(raw)

    def openai(self, cap, stream):
        """(why it ended, the arguments of its calls as sent)"""
        r = self.post("/v1/chat/completions", {"max_tokens": cap, "stream": stream, "chat_template_kwargs": {"enable_thinking": False},
                                               "tools": [{"type": "function", "function": t} for t in TOOLS]})
        if not stream:
            choice = r["choices"][0]
            return choice["finish_reason"], [c["function"]["arguments"] for c in choice["message"].get("tool_calls") or []]
        args = {}
        for choice in (c for e in r for c in e["choices"]):
            for piece in choice["delta"].get("tool_calls") or []:
                args[piece["index"]] = args.get(piece["index"], "") + (piece["function"].get("arguments") or "")
        return next(c["finish_reason"] for e in r for c in e["choices"] if c["finish_reason"]), list(args.values())

    def anthropic(self, cap, stream):
        r = self.post("/v1/messages", {"max_tokens": cap, "stream": stream, "thinking": {"type": "disabled"},
                                       "tools": [{"name": t["name"], "input_schema": t["parameters"]} for t in TOOLS]})
        if not stream:
            return r["stop_reason"], [json.dumps(b["input"]) for b in r["content"] if b["type"] == "tool_use"]
        args = {e["index"]: "" for e in r if e["type"] == "content_block_start" and e["content_block"]["type"] == "tool_use"}
        for e in r:
            if e["type"] == "content_block_delta" and e["delta"]["type"] == "input_json_delta":
                args[e["index"]] += e["delta"]["partial_json"]
        return next(e["delta"]["stop_reason"] for e in r if e["type"] == "message_delta"), list(args.values())

    def models(self):
        """Each model's server with "ls, then a file that quotes a call": (its name, how many tokens the first call has, all)."""
        for name, write, options in (("qwen", call, {}), ("qwen4", call, {"tok": Qwen4Tok, "dialect": Qwen4()}),
                                     ("nemochonk", json_call, {"tok": MistralTok, "dialect": Mistral5(), "end": EOS})):
            gap = "" if name == "nemochonk" else "\n"
            self.reply(write(*B) + gap + write("write", {"content": "See\n" + write(*NOW) + "\nend", "path": "p"}), **options)
            yield name, len(self.tok.encode(write(*B), parse_special=True)), len(self.engine.script) - 1

    def test_both_apis_name_the_cap(self):
        for name, first, tokens in self.models():
            for cap, stream in itertools.product(range(first - 12, tokens), (False, True)):
                for ask, reason in ((self.openai, "length"), (self.anthropic, "max_tokens")):
                    with self.subTest(model=name, cap=cap, stream=stream, api=ask.__name__):
                        ended, sent = ask(cap, stream)
                        self.assertEqual(ended, reason)
                        self.assertEqual([json.loads(a) for a in sent if whole_json(a)], [B[1]] if cap >= first else [])
                        self.assertTrue(stream or all(map(whole_json, sent)))

    def test_a_cancelled_reply_finishes_no_open_call(self):
        for name, first, tokens in self.models():
            for stop, stream in itertools.product(range(first - 12, tokens), (False, True)):
                cancel = threading.Event()

                def generate(*args, **kwargs):
                    for n, t in enumerate(MockEngine.generate(self.engine, *args, **kwargs), 1):
                        yield t
                        if n == stop:
                            cancel.set()
                self.engine.generate = generate
                run = list(self.service.run(self.tok.encode("Q"), False, TOOLS, 4000, {}, cancel, stream_tools=stream))
                with self.subTest(model=name, stop=stop, stream=stream):
                    done, parsed = outcome([x for kind, x in run if kind == "event"])
                    self.assertEqual([x["finish"] for kind, x in run if kind == "done"], ["cancel"])
                    self.assertEqual(done, [B] if stop >= first else [])
                    self.assertEqual(parsed, done if stream else [])

    def test_a_retry_takes_the_whole_abandoned_call_out_of_the_answer(self):
        """The file quotes an opening and prose follows: the reply is asked for again, and no head of the call stays in the text."""
        self.reply("I will write it.\n\n" + call(*DOCS) + "\nNow list.\n" + call(*B), call(*DOCS))
        request = {"max_tokens": 4000, "stream": False}
        r = self.post("/v1/chat/completions", {**request, "chat_template_kwargs": {"enable_thinking": False},
                                               "tools": [{"type": "function", "function": t} for t in TOOLS]})
        message = r["choices"][0]["message"]
        self.assertEqual((message["content"], [json.loads(c["function"]["arguments"]) for c in message["tool_calls"]]),
                         ("I will write it.", [DOCS[1]]))
        prompt = self.tok.decode(self.engine.requests[-1][0])
        self.assertNotIn("`NAME`", prompt)                          # a name that the file quotes is not one the call used
        self.assertIn("not in a form that can be read", prompt)

    def test_both_apis_write_a_file_that_quotes_an_opening_call(self):
        self.reply("\n".join(call(*c) for c in (B, DOCS, A)))
        for (ask, reason), stream in itertools.product(((self.openai, "tool_calls"), (self.anthropic, "tool_use")), (False, True)):
            with self.subTest(stream=stream, api=ask.__name__):
                ended, sent = ask(4000, stream)
                self.assertEqual((ended, [json.loads(a) for a in sent]), (reason, [B[1], DOCS[1], A[1]]))


def whole_json(text):
    try:
        json.loads(text)
        return True
    except ValueError:
        return False


if __name__ == "__main__":
    unittest.main()
