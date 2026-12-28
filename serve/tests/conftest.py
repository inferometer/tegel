"""Speed up HTTPServer.shutdown() in tests by lowering BaseServer.serve_forever's default poll_interval.
Repeat a failed test during which the whole process stood still."""
import socketserver
import threading
import time

import pytest
from _pytest.runner import runtestprotocol

_orig_serve_forever = socketserver.BaseServer.serve_forever


def _fast_serve_forever(self, poll_interval=0.01):
    return _orig_serve_forever(self, poll_interval=poll_interval)


socketserver.BaseServer.serve_forever = _fast_serve_forever


# A process that is stopped for a while (a suspended PC, a frozen slice) finds the deadlines of its requests passed when it goes on. A thread
# that does nothing but sleep sees that: it wakes seconds late.
STILL_S = 5.0
_still = [0.0]


def _watch():
    while True:
        before = time.monotonic()
        time.sleep(0.5)
        if (late := time.monotonic() - before - 0.5) > STILL_S:
            _still[0] += late


threading.Thread(target=_watch, name="standstill", daemon=True).start()


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_protocol(item, nextitem):
    item.ihook.pytest_runtest_logstart(nodeid=item.nodeid, location=item.location)
    before = _still[0]
    reports = runtestprotocol(item, nextitem=nextitem, log=False)
    if any(r.failed for r in reports):
        time.sleep(1)                                           # the watcher may wake after the test
        if _still[0] > before:
            print(f"{item.nodeid}: repeated, the process stood still for {_still[0] - before:.0f} s")
            item._initrequest()
            reports = runtestprotocol(item, nextitem=nextitem, log=False)
    for report in reports:
        item.ihook.pytest_runtest_logreport(report=report)
    item.ihook.pytest_runtest_logfinish(nodeid=item.nodeid, location=item.location)
    return True
