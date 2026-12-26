"""Multi-replica pool routing behind one server."""
from __future__ import annotations

import json
import time
import unittest
from unittest.mock import Mock

from serve.engine.errors import EngineDied
from serve.router import Router
from serve.service import Service
from serve.tests.test_router import Base, SwapEngine


class PoolRouting(Base):
    def make_router(self):
        primary = self.svcs["A"]
        second = SwapEngine(primary.tok, "A replica", self.events, reply="Think.</think>GPU one.")
        self.engines["A replica"] = second
        replica = Service(second, primary.tok, primary.template, model_name="A")
        primary.gpu_index, replica.gpu_index = 0, 1
        primary.gpu_indices, replica.gpu_indices = [0], [1]
        replica.share_model_state(primary)
        return Router(list(self.svcs.values()), pools={primary: [primary, replica]})

    def test_cache_clear_reaches_the_replica_still_loaded_after_idle_unload(self):
        primary = self.svcs["A"]
        self.router.current = primary
        replicas = self.router.pools[primary]
        figures = dict(conversations=3, ram_mib=12, disk_conversations=2, disk_mib=40)
        for idle, live in (replicas, replicas[::-1]):
            with self.subTest(idle=idle.gpu_index):
                idle.engine.restart()
                live.engine.restart()
                idle.last_request_at = time.time() - 120
                self.assertEqual(self.router.unload(idle, idle_for=60), "unloaded")
                live.engine.clear_cache = Mock(return_value=figures)
                status, raw = self.post("/v1/cache/clear", {})
                self.assertEqual(status, 200)
                live.engine.clear_cache.assert_called_once_with()
                body = json.loads(raw)
                self.assertEqual({k: body[k] for k in figures}, figures)
                rows = body["models"]
                self.assertEqual(rows[live.gpu_index], {"model": "A", "status": "ok", **figures})
                self.assertEqual(rows[idle.gpu_index]["status"], "error")
                self.assertIn("not loaded", rows[idle.gpu_index]["error"])

    def test_cache_clear_keeps_the_primary_error_only_if_no_replica_answers(self):
        first, second = self.router.pools[self.svcs["A"]]
        self.router.current = first
        first.engine.restart()
        second.engine.restart()
        first.engine.clear_cache = Mock(side_effect=TimeoutError("late"))
        second.engine.clear_cache = Mock(side_effect=EngineDied("ended"))
        status, raw = self.post("/v1/cache/clear", {})
        self.assertEqual((status, json.loads(raw)["error"]["message"]), (504, "late"))
        second.engine.clear_cache.assert_called_once_with()

        second.engine.clear_cache = Mock(return_value=dict(conversations=0, ram_mib=0, disk_conversations=0, disk_mib=0))
        status, raw = self.post("/v1/cache/clear", {})
        self.assertEqual(status, 200)
        rows = json.loads(raw)["models"]
        self.assertEqual(rows[0], {"model": "A", "status": "error", "error": "late"})
        self.assertEqual(rows[1]["status"], "ok")
