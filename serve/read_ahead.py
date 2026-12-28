"""How the next prompt of a chat will begin, told to an engine that reads it while no request is there (its --read-ahead).

A client that sends replies back without their thinking makes the engine read each of them again at the next turn. When it
did so with the earlier replies of a chat, the server renders the chat with this reply as that client will send it, and
hands the engine what comes before the next message. The engine compares it with what it holds, so a wrong guess
costs a short read and never a wrong answer."""
import functools
import os
import threading

from serve.frontend import media_of
from serve.prompt import PromptText

PAUSE_S = 0.5               # without a request, before the engine is told
SPARE_TOKENS = 4            # where the next message's text may join the tokens before it


def sent_back(messages, kwargs, reply, thought: bool):
    """`messages` with `reply` as this client will send it back, or None when nothing of it is likely to be dropped:
    the reply has no thinking, no earlier reply says what the client does, or it sends the thinking back."""
    earlier = [m for m in messages if m.get("role") == "assistant"]
    if not thought or not earlier or media_of(messages):
        return None
    if any(m.get("reasoning_content") for m in earlier):
        return None
    return [*messages, reply]


def next_begins(render, messages, tools, kwargs, count):
    """(prompt text with its spans and cuts, tokens at its end that are not certain) of the next request: what two different
    next messages have in common. `count(text)`: its tokens."""
    calls = messages[-1].get("tool_calls")
    ends = [{"role": "tool", "content": text, "_call_id": calls[0].get("_call_id")} if calls else {"role": "user", "content": text}
            for text in ("a", "b")]
    (text, plain, cuts), (other, _, _) = (render([*messages, end], tools, kwargs) for end in ends)
    same = len(os.path.commonprefix([text, other]))
    return text, plain, cuts, count(text[same:]) + SPARE_TOKENS


class ReadAhead:
    """One server's: what its last request asked, and the pause after it."""

    def __init__(self, svc):
        self.svc, self.lock = svc, threading.Lock()
        self.asked = 0              # requests so far: a pause that another request ended says nothing
        self.last = None            # the last request's messages
        self.timer = None

    def on(self) -> bool:
        info = getattr(self.svc.engine, "info", None)
        return bool(isinstance(info, dict) and info.get("read_ahead")) and hasattr(self.svc.engine, "read_ahead")

    def begins(self, messages) -> bool:
        """A request; whether it goes on with the chat of the one before it."""
        with self.lock:
            self.asked += 1
            if self.timer is not None:
                self.timer.cancel()
            before, self.last = self.last, messages
        return bool(before and messages) and len(messages) > len(before) and messages[:len(before)] == before

    def ended(self, messages, tools, kwargs, reply, thought: bool) -> None:
        with self.lock:
            asked = self.asked
            messages = sent_back(messages, kwargs, reply, thought)
            if messages is None:
                return
            self.timer = threading.Timer(PAUSE_S, self.tell, (asked, messages, tools, kwargs))
            self.timer.daemon = True
            self.timer.start()

    def tell(self, asked, messages, tools, kwargs) -> None:
        svc = self.svc
        try:
            def quiet():
                with svc.status_lock:
                    return asked == self.asked and not svc.status.get("busy") and not svc.status.get("queued")
            if not quiet() or not svc.engine.alive():
                return
            text, plain, cuts, drop = next_begins(svc.render_text, messages, tools, svc.thinking_kwargs(kwargs),
                                                  lambda t: len(svc.tok.encode(t, parse_special=True)))
            if quiet():
                svc.engine.read_ahead(PromptText(svc.tok, text, plain, cuts=cuts), drop)
        except Exception as e:      # a guess at a later request must not end anything
            print(f"[server] read ahead: {type(e).__name__}: {e}", flush=True)


def watched(run):
    """Service.run, whose reply is noted for the chat's next request."""
    @functools.wraps(run)
    def inner(self, ids, *args, **kw):
        ahead, chat = self.ahead, getattr(self.request_ctx, "chat", None)
        self.request_ctx.chat = None
        if not ahead.on() or chat is None:
            ahead.begins(None)
            yield from run(self, ids, *args, **kw)
            return
        goes_on, text, calls, thought = ahead.begins(chat[0]), [], [], False
        events = run(self, ids, *args, **kw)
        try:
            for kind, x in events:
                if kind == "event":
                    if x.kind == "content":
                        text.append(x.text or "")
                    elif x.kind == "tool_call":
                        calls.append({"function": {"name": x.call.name, "arguments": x.call.arguments}, "_call_id": x.call.id})
                    elif x.kind == "reasoning" and x.text:
                        thought = True
                elif kind == "done" and x.get("finish") == "stop" and goes_on:
                    ahead.ended(*chat, {"role": "assistant", "content": "".join(text), **({"tool_calls": calls} if calls else {})}, thought)
                yield kind, x
        finally:
            events.close()
    return inner
