"""The line of requests waiting for a single-stream model's turn, and who goes next.

With several clients on one slot, first come first served makes a short turn wait behind every long read before it.
The line lets the chat the engine served last go on first (its cache is on the card), then the request with the least
to read, and a request that later ones have passed `PASSES` times is next, whatever it has to read. A client session's
requests keep their order, and a request that is alone in the line goes at once, so one client sees no difference. The line holds no engine state: what a request has to read
is estimated from the prompts served before it (`ChatBook`). Pure bookkeeping, so it is tested without an engine.
"""
from __future__ import annotations

import array
import collections
import hashlib
import threading
import time

ORDERS = ("short-first", "first-come")
PASSES = 1                  # --turn-passes: later requests that may go before a waiting one, then it is next; 0: arrival order
BOOK_CHATS = 16             # the chats remembered: the engine's slot and its parked conversations
TOKEN_BLOCK = 1024          # a prompt of token ids is compared in blocks of so many tokens
TEXT_BLOCK = 4096           # a prompt of text in blocks of so many characters, about as many tokens


def prompt_marks(prompt) -> tuple[tuple[bytes, ...], int, int]:
    """(`marks`, `block`, `length`) of a prompt: a digest of its start up to each whole block, the block's size in
    tokens and the prompt's length in tokens. Two prompts share a start of at least as many blocks as marks agree.
    `prompt` is a list of token ids or a prompt the engine tokenizes (its `text`); the two kinds never agree."""
    text = getattr(prompt, "text", None)
    h = hashlib.blake2b(digest_size=8, person=b"text" if text is not None else b"ids")
    marks = []
    if text is not None:
        for at in range(0, len(text) - TEXT_BLOCK + 1, TEXT_BLOCK):
            h.update(text[at:at + TEXT_BLOCK].encode("utf-8", "surrogatepass"))
            marks.append(h.digest())
        return tuple(marks), TEXT_BLOCK // 4, max(1, len(text) // 4)
    try:
        ids = array.array("q", prompt)
    except (TypeError, OverflowError):              # not plain token ids: no start to compare
        return (), TOKEN_BLOCK, len(prompt)
    for at in range(0, len(ids) - TOKEN_BLOCK + 1, TOKEN_BLOCK):
        h.update(ids[at:at + TOKEN_BLOCK].tobytes())
        marks.append(h.digest())
    return tuple(marks), TOKEN_BLOCK, len(ids)


def shared_blocks(a, b) -> int:
    """How many leading marks of `a` and `b` agree."""
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


class ChatBook:
    """The prompts served last, newest last: what a new prompt shares with them is what the engine need not read."""

    def __init__(self):
        self._chats: collections.OrderedDict[int, tuple] = collections.OrderedDict()   # chat -> marks of its last prompt
        self._next = 0
        self.last: int | None = None    # the chat served last

    def match(self, marks) -> tuple[int, int | None]:
        """(`blocks`, `chat`): the most leading blocks a remembered prompt shares with `marks`, and the chat that
        `marks` continues, if any: one whose whole last prompt it starts with (the last served among several)."""
        most, chat = 0, None
        for key, held in self._chats.items():
            n = shared_blocks(marks, held)
            most = max(most, n)
            if held and n == len(held):
                chat = key
        return most, chat

    def served(self, marks) -> None:
        """A prompt was handed to the engine: it replaces the chat it continues, or is a new one."""
        _, chat = self.match(marks)
        if chat is None:
            chat, self._next = self._next, self._next + 1
        self._chats[chat] = marks
        self._chats.move_to_end(chat)
        while len(self._chats) > BOOK_CHATS:
            self._chats.popitem(last=False)
        self.last = chat


class TurnLine:
    """Who waits for the turn, and who takes it when it is free. `take` blocks; the caller ends its turn with `done`."""

    def __init__(self, order: str = ORDERS[0], passes: int = PASSES):
        if order not in ORDERS:
            raise ValueError(f"the turn order is one of {', '.join(ORDERS)}, not {order!r}")
        if not passes >= 0:
            raise ValueError(f"a waiting request is passed 0 times or more, not {passes!r}")
        self.order, self.passes = order, passes
        self.cv = threading.Condition()
        self.book = ChatBook()
        self._waiting: dict[object, dict] = {}      # in arrival order
        self._busy = False                          # a request has the turn

    def join(self, key, prompt, session=None) -> None:
        """`key`'s request waits from now on. `session` names its client session, None when it gave none."""
        marks, block, length = prompt_marks(prompt) if self.order == "short-first" else ((), 1, 0)
        with self.cv:
            self._waiting[key] = {"session": session, "marks": marks, "block": block, "length": length, "passed": 0}
            self.cv.notify_all()

    def leave(self, key) -> None:
        """`key` no longer waits (cancelled, or closed by its client)."""
        with self.cv:
            if self._waiting.pop(key, None) is not None:
                self.cv.notify_all()

    def next_key(self):
        """The waiting request the free turn goes to, None with nobody waiting. Caller holds `cv`."""
        if not self._waiting:
            return None
        if self.order == "first-come":
            return next(iter(self._waiting))
        first, seen = [], set()                     # each session's oldest request: a session keeps its order
        for key, w in self._waiting.items():
            if w["session"] is None or w["session"] not in seen:
                first.append(key)
            if w["session"] is not None:
                seen.add(w["session"])
        for key in first:                           # in arrival order: the oldest that was passed often enough
            if self._waiting[key]["passed"] >= self.passes:
                return key
        best, best_cost = None, None
        for key in first:
            w = self._waiting[key]
            blocks, chat = self.book.match(w["marks"])
            cost = (chat is None or chat != self.book.last, max(0, w["length"] - blocks * w["block"]))
            if best is None or cost < best_cost:    # equal: the older stays
                best, best_cost = key, cost
        return best

    def take(self, key, timeout: float) -> bool:
        """Wait up to `timeout` seconds for `key`'s turn; True once it has it (it left the line and holds the turn)."""
        end = time.monotonic() + timeout
        with self.cv:
            while self._busy or self.next_key() is not key:
                left = end - time.monotonic()
                if left <= 0 or key not in self._waiting:
                    return False
                self.cv.wait(timeout=left)
            for other, w in self._waiting.items():  # in arrival order: those before `key` are passed once more
                if other is key:
                    break
                w["passed"] += 1
            self.book.served(self._waiting.pop(key)["marks"])
            self._busy = True
            return True

    def done(self) -> None:
        """The request that had the turn gives it up."""
        with self.cv:
            self._busy = False
            self.cv.notify_all()
