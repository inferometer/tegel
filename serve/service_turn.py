"""A request's wait for its turn: the VRAM resize queue and the single-stream line (serve/turn_line.py), with keep-alives."""
from __future__ import annotations

from serve.service_core import QUEUE_BEAT_S


class ServiceTurn:
    """Service's queue: where a request waits until the engine is its own."""

    def _vram_gate(self, cancel):
        """A request waits here while a resize is queued, with keep-alives; False when it was cancelled."""
        while True:
            with self.vram_cv:
                if self.vram_queued is None:
                    return True
                self.vram_cv.wait(timeout=QUEUE_BEAT_S)
                if self.vram_queued is None:
                    return True
            if cancel.is_set():
                return False
            yield "ping", None

    def _unqueue(self, wait_key) -> None:
        """The request is no longer waiting."""
        with self.status_lock:
            self.status["queued"] -= 1
            self.waiting.pop(id(wait_key), None)

    def _single_turn(self, cancel, wait_key, turn, prompt, session):
        """Wait for the single stream: the line decides whose turn it is, then the engine's lock is taken (a load or a
        sleep may hold it). Yields ("ping", None) keep-alives; the release is registered on `turn`. False when the
        request was cancelled meanwhile: it has left the line, and the caller closes `turn`."""
        # A request waiting for the single turn sends a keep-alive now and then, so a client with a stream idle
        # timeout does not abort a healthy queued request; one that left while queued gives its place up.
        self.turns.join(wait_key, prompt, session)
        try:
            while not self.turns.take(wait_key, QUEUE_BEAT_S):
                if cancel.is_set():
                    return False
                yield "ping", None
            turn.callback(self.turns.done)
            while not cancel.is_set():
                if self.fifo.acquire(timeout=QUEUE_BEAT_S):
                    turn.callback(self.fifo.release)
                    return not cancel.is_set()      # cancellation may win while the lock is acquired
                if not cancel.is_set():
                    yield "ping", None
            return False
        finally:
            self.turns.leave(wait_key)              # cancelled or closed by the consumer at a ping; no-op once it has the turn

    def _wait_turn(self, cancel, wait_key, turn, prompt, session):
        """Wait for the request's turn, yielding ("ping", None) keep-alives; the turn's release is registered on `turn`.
        `prompt` and `session` are what the line orders by.
        False when it was cancelled while queued (already unqueued, `turn` closed)."""
        try:
            open_gate = yield from self._vram_gate(cancel)   # a queued VRAM resize goes first
        except BaseException:                        # the consumer closed us at a ping: no longer queued
            self._unqueue(wait_key)
            raise
        if not open_gate:                            # cancelled while queued
            self._unqueue(wait_key)
            return False
        if getattr(self.engine, "batch", 0):         # batch slots run requests concurrently, so no fifo
            return True
        try:
            got = yield from self._single_turn(cancel, wait_key, turn, prompt, session)
        except BaseException:                        # the consumer closed us at a ping: no longer queued
            turn.close()
            self._unqueue(wait_key)
            raise
        if not got:
            turn.close()
            self._unqueue(wait_key)
            return False
        return True
