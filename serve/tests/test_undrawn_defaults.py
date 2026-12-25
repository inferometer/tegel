"""A server default for a sampler field the loaded model cannot draw with is left out once; a request's own field is not."""
import contextlib
import io
import threading
import unittest

from serve.engine.mock import MockEngine
from serve.models.qwen import Qwen
from serve.service import Service
from serve.util.text import ByteTokenizer


class UndrawnDefaults(unittest.TestCase):
    def loaded(self, info):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "ok", max_context=4096), tok, Qwen().template("{{ x }}"), dialect=Qwen(),
                      sampling_defaults={"temperature": 0.7, "thinking_temperature": 0.6, "top_a": 0.1})
        svc.engine.info = info
        svc.loaded = lambda: False
        svc._ensure_loaded = lambda: None
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            svc.ensure_loaded()
            svc.ensure_loaded()
        return svc, said.getvalue()

    def sent(self, svc, sampling):
        list(svc.run(svc.tok.encode("x"), True, None, 4, sampling, threading.Event()))
        return svc.engine.requests[-1][1]

    def test_the_defaults_go_and_the_requests_own_field_stays(self):
        svc, said = self.loaded({"context": 4096, "undrawn": "thinking_temperature,tfs,top_a"})
        self.assertEqual(svc.sampling_defaults, {"temperature": 0.7})
        self.assertEqual(said.count("no default thinking_temperature, top_a"), 1)
        self.assertNotIn("think_close", self.sent(svc, {}))
        self.assertEqual(self.sent(svc, {"thinking_temperature": 0.4})["thinking_temperature"], 0.4)

    def test_a_model_that_draws_with_all_keeps_them(self):
        svc, said = self.loaded({"context": 4096})
        self.assertEqual((svc.sampling_defaults["thinking_temperature"], said), (0.6, ""))
        self.assertEqual(self.sent(svc, {})["thinking_temperature"], 0.6)


if __name__ == "__main__":
    unittest.main()
