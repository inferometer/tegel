"""The line for a one-slot model's turn: who goes next, a session's order, how often a request is passed, leaving, and one client."""
import threading
import unittest
from pathlib import Path

from serve import service_turn, turn_line
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.prompt import PromptText
from serve.service import Service
from serve.turn_line import ChatBook, TurnLine, prompt_marks, shared_blocks
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
B = turn_line.TOKEN_BLOCK


def chat(seed: int, blocks: float, start=()) -> list[int]:
    """A prompt of `blocks` blocks of tokens that only prompts of the same `seed` share, after `start`."""
    return list(start) + [seed * 1000003 + i for i in range(int(blocks * B))]


def order_of(line, keys):
    """The order the waiting `keys` get the turn in, each ending its turn before the next one takes it."""
    out = []
    for _ in keys:
        with line.cv:
            key = line.next_key()
        assert line.take(key, 0)
        out.append(key)
        line.done()
    return out


class Marks(unittest.TestCase):
    def test_a_longer_prompt_of_the_same_chat_shares_every_whole_block(self):
        a, b = chat(1, 3.5), chat(1, 5.25)
        self.assertEqual(shared_blocks(prompt_marks(a)[0], prompt_marks(b)[0]), 3)
        self.assertEqual(prompt_marks(b)[1:], (B, len(b)))

    def test_other_chats_share_only_their_common_start(self):
        start = chat(9, 2)
        a, b = chat(1, 2, start), chat(2, 2, start)
        self.assertEqual(shared_blocks(prompt_marks(a)[0], prompt_marks(b)[0]), 2)

    def test_text_and_ids_never_agree_and_text_counts_tokens_by_four_characters(self):
        text = "a" * (turn_line.TEXT_BLOCK * 2 + 10)
        marks, block, length = prompt_marks(PromptText(ByteTokenizer(), text))
        self.assertEqual((len(marks), block, length), (2, turn_line.TEXT_BLOCK // 4, len(text) // 4))
        ids = [ord("a")] * len(text)
        self.assertEqual(shared_blocks(marks, prompt_marks(ids)[0]), 0)

    def test_a_prompt_that_is_not_plain_ids_has_no_marks(self):
        self.assertEqual(prompt_marks([1, "x", 3]), ((), B, 3))


class Book(unittest.TestCase):
    def test_a_new_chat_with_the_shared_start_does_not_continue_another(self):
        start = chat(9, 4)
        book = ChatBook()
        book.served(prompt_marks(chat(1, 3, start))[0])
        blocks, same = book.match(prompt_marks(chat(2, 3, start))[0])
        self.assertEqual((blocks, same), (4, None))
        blocks, same = book.match(prompt_marks(chat(1, 5, start))[0])
        self.assertEqual((blocks, same), (7, book.last))

    def test_the_book_forgets_the_chat_served_longest_ago(self):
        book = ChatBook()
        for seed in range(turn_line.BOOK_CHATS + 1):
            book.served(prompt_marks(chat(seed, 2))[0])
        self.assertEqual(book.match(prompt_marks(chat(0, 3))[0]), (0, None))
        self.assertEqual(book.match(prompt_marks(chat(1, 3))[0])[0], 2)


class Line(unittest.TestCase):
    def setUp(self):
        self.line = TurnLine()

    def busy_with(self, prompt):
        """A request with `prompt` has the turn."""
        self.line.join("running", prompt)
        self.assertTrue(self.line.take("running", 0))

    def test_a_request_alone_goes_at_once(self):
        self.line.join("a", chat(1, 50))
        self.assertTrue(self.line.take("a", 0))

    def test_nobody_takes_a_turn_that_is_held(self):
        self.busy_with(chat(1, 2))
        self.line.join("a", chat(2, 1))
        self.assertFalse(self.line.take("a", 0.01))
        self.line.done()
        self.assertTrue(self.line.take("a", 0))

    def test_the_chat_served_last_goes_on_then_the_least_to_read(self):
        self.busy_with(chat(1, 10))
        self.line.join("long", chat(2, 30))
        self.line.join("short", chat(3, 4))
        self.line.join("same chat", chat(1, 22))        # 12 blocks to read, but its cache is on the card
        self.line.done()
        self.assertEqual(order_of(self.line, ["long", "short", "same chat"]), ["same chat", "long", "short"])   # "long" was passed once

    def test_with_more_passes_the_least_to_read_goes_on_first(self):
        line = TurnLine(passes=2)
        line.join("running", chat(1, 10))
        self.assertTrue(line.take("running", 0))
        for key, prompt in (("long", chat(2, 30)), ("short", chat(3, 4)), ("same chat", chat(1, 22))):
            line.join(key, prompt)
        line.done()
        self.assertEqual(order_of(line, range(3)), ["same chat", "short", "long"])

    def test_what_a_served_chat_shares_is_not_read(self):
        self.busy_with(chat(1, 40))
        self.line.done()
        self.busy_with(chat(2, 2))
        self.line.join("new", chat(3, 6))
        self.line.join("back to the first", chat(1, 43))    # 43 blocks long, 3 to read
        self.line.done()
        self.assertEqual(order_of(self.line, ["new", "back to the first"]), ["back to the first", "new"])

    def test_equal_requests_go_in_arrival_order(self):
        self.busy_with(chat(1, 1))
        for key in "abc":
            self.line.join(key, chat(ord(key), 5))
        self.line.done()
        self.assertEqual(order_of(self.line, "abc"), list("abc"))

    def test_a_session_keeps_its_order(self):
        self.busy_with(chat(1, 1))
        self.line.join("s long", chat(2, 30), session="s")
        self.line.join("s short", chat(3, 1), session="s")
        self.line.join("t middle", chat(4, 8), session="t")
        self.line.done()
        self.assertEqual(order_of(self.line, [1, 2, 3]), ["t middle", "s long", "s short"])

    def test_requests_without_a_session_are_ordered_freely(self):
        self.busy_with(chat(1, 1))
        self.line.join("long", chat(2, 30))
        self.line.join("short", chat(3, 1))
        self.line.done()
        self.assertEqual(order_of(self.line, [1, 2]), ["short", "long"])

    def test_a_request_passed_often_enough_is_next(self):
        self.busy_with(chat(1, 1))
        self.line.join("long", chat(2, 30))
        for n in range(turn_line.PASSES):
            self.line.join(n, chat(3 + n, 1))
            with self.line.cv:
                self.assertEqual(self.line.next_key(), n)
            self.line.done()
            self.assertTrue(self.line.take(n, 0))
        self.line.join("short", chat(9, 1))
        with self.line.cv:
            self.assertEqual(self.line.next_key(), "long")

    def test_only_the_requests_that_came_before_are_passed(self):
        line = TurnLine(passes=1)
        line.join("running", chat(1, 1))
        self.assertTrue(line.take("running", 0))
        for key, prompt in (("long", chat(2, 30)), ("short", chat(3, 1)), ("longer", chat(4, 40)), ("shorter", chat(5, 0.5))):
            line.join(key, prompt)
        line.done()                                 # "shorter" passes all three, then the oldest of them is next
        self.assertEqual(order_of(line, range(4)), ["shorter", "long", "short", "longer"])

    def test_a_request_behind_its_sessions_own_is_passed_too(self):
        line = TurnLine(passes=1)
        line.join("running", chat(1, 1))
        self.assertTrue(line.take("running", 0))
        line.join("a1", chat(2, 30), session="a")
        line.join("a2", chat(3, 30), session="a")
        line.join("short", chat(4, 1))
        line.done()
        self.assertEqual(order_of(line, range(2)), ["short", "a1"])
        line.join("late", chat(5, 1))
        self.assertEqual(order_of(line, range(2)), ["a2", "late"])

    def test_no_passes_is_arrival_order(self):
        line = TurnLine(passes=0)
        line.join("running", chat(1, 1))
        self.assertTrue(line.take("running", 0))
        for key, prompt in (("long", chat(2, 30)), ("short", chat(3, 1)), ("same", chat(1, 2))):
            line.join(key, prompt)
        line.done()
        self.assertEqual(order_of(line, ["long", "short", "same"]), ["long", "short", "same"])
        with self.assertRaises(ValueError):
            TurnLine(passes=-1)

    def test_a_request_that_left_gives_its_place_up(self):
        self.busy_with(chat(1, 1))
        self.line.join("short", chat(2, 1))
        self.line.join("long", chat(3, 30))
        self.line.leave("short")
        self.line.done()
        self.assertFalse(self.line.take("short", 0))
        self.assertTrue(self.line.take("long", 0))

    def test_first_come_keeps_arrival_order(self):
        line = TurnLine("first-come")
        line.join("running", chat(1, 10))
        self.assertTrue(line.take("running", 0))
        line.join("long", chat(2, 30))
        line.join("same chat", chat(1, 11))
        line.join("short", chat(3, 1))
        line.done()
        self.assertEqual(order_of(line, [1, 2, 3]), ["long", "same chat", "short"])

    def test_an_unknown_order_is_refused(self):
        with self.assertRaises(ValueError):
            TurnLine("shortest")


class ServedOrder(unittest.TestCase):
    """Three clients on one mock engine: the engine sees their prompts in the line's order."""

    def setUp(self):
        self.beat = service_turn.QUEUE_BEAT_S
        service_turn.QUEUE_BEAT_S = 0.02

    def tearDown(self):
        service_turn.QUEUE_BEAT_S = self.beat

    def service(self):
        tok = ByteTokenizer()
        engine = MockEngine(tok, "ok", max_context=1 << 20)
        return Service(engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))

    def served(self, svc, prompts, raw=False, cancel_at=None):
        """The prompts' lengths in the order the engine got them: each request arrives while the turn is held."""
        svc.turns.join("held", [1])
        self.assertTrue(svc.turns.take("held", 0))
        gens, cancels = [], []
        for ids in prompts:
            cancels.append(threading.Event())
            gens.append(svc.run_raw(ids, 8, {}, cancels[-1]) if raw else svc.run(ids, False, None, 8, {}, cancels[-1]))
            self.assertEqual(next(gens[-1])[0], "ping")     # it waits in the line
        if cancel_at is not None:
            cancels[cancel_at].set()
        self.assertEqual(svc.status["queued"], len(prompts))
        svc.turns.done()
        threads = [threading.Thread(target=lambda g=g: [None for _ in g]) for g in gens]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=20)
        self.assertEqual(svc.status["queued"], 0)
        return [len(ids) for ids, _ in svc.engine.requests]

    def test_short_first_by_default(self):
        for raw in (False, True):
            with self.subTest(raw=raw):
                prompts = [chat(1, 6), chat(2, 1), chat(3, 3)]
                self.assertEqual(self.served(self.service(), prompts, raw), [B, 6 * B, 3 * B])    # the long one is passed once

    def test_first_come(self):
        svc = self.service()
        svc.turns = TurnLine("first-come")
        self.assertEqual(self.served(svc, [chat(1, 6), chat(2, 1), chat(3, 3)]), [6 * B, B, 3 * B])

    def test_a_cancelled_request_is_not_served_and_holds_nobody_up(self):
        for raw in (False, True):
            with self.subTest(raw=raw):
                prompts = [chat(1, 6), chat(2, 1), chat(3, 3)]
                # the cancelled request had the turn before it saw the cancel, which passed the long one once
                self.assertEqual(self.served(self.service(), prompts, raw, cancel_at=1), [6 * B, 3 * B])

    def test_one_client_is_served_as_it_comes(self):
        svc = self.service()
        for blocks in (6, 1, 3):                            # each request ends before the next arrives
            list(svc.run(chat(blocks, blocks), False, None, 8, {}, threading.Event()))
        self.assertEqual([len(ids) for ids, _ in svc.engine.requests], [6 * B, B, 3 * B])

    def test_a_request_closed_while_it_waits_leaves_the_line(self):
        svc = self.service()
        svc.turns.join("held", [1])
        self.assertTrue(svc.turns.take("held", 0))
        gen = svc.run(chat(1, 2), False, None, 8, {}, threading.Event())
        self.assertEqual(next(gen)[0], "ping")
        gen.close()
        self.assertEqual(svc.status["queued"], 0)
        svc.turns.done()
        with svc.turns.cv:
            self.assertIsNone(svc.turns.next_key())
        self.assertEqual([k for k, _ in svc.run(chat(2, 1), False, None, 8, {}, threading.Event())][-1], "done")


if __name__ == "__main__":
    unittest.main()
