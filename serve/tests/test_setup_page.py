"""The setup's page over HTTP, on the stand-ins of test_setup: what it does, and above all what it refuses."""
import http.client
import json
import re
import time

import pytest

from serve import setup_page
from serve.tests.test_setup import arrive, drafts, free, hub, pc, posix  # noqa: F401 - fixtures

pytestmark = posix


@pytest.fixture
def page(pc):  # noqa: F811
    p = setup_page.Page(pc)
    pc.check()
    arrive(pc, "choose")
    yield p
    p.close()


def ask(page, method, path, body=None, **headers):
    """One request exactly as given: no header is added but the length."""
    c = http.client.HTTPConnection("127.0.0.1", page.port, timeout=10)
    c.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
    data = b"" if body is None else body if isinstance(body, bytes) else json.dumps(body).encode()
    for name, value in {"Host": f"127.0.0.1:{page.port}", "Content-Length": str(len(data)), **headers}.items():
        if value is not None:
            c.putheader(name.replace("_", "-"), value)
    c.endheaders(data)
    r = c.getresponse()
    out = r.status, r.read(), r
    c.close()
    return out


def good(page):
    return {"Origin": f"http://127.0.0.1:{page.port}", "X_Setup_Token": page.token, "Content_Type": "application/json"}


def test_the_page_brings_its_token_and_is_for_this_pc(page):
    status, body, r = ask(page, "GET", "/")
    assert status == 200 and re.search(rb'name="setup-token" content="([^"]+)"', body)[1].decode() == page.token
    assert "frame-ancestors 'none'" in r.getheader("Content-Security-Policy") and r.getheader("Access-Control-Allow-Origin") is None
    assert r.getheader("Cache-Control") == "no-store" and page.httpd.server_address[0] == "127.0.0.1"
    assert re.findall(rb'(?:src|href)="([^"]+)"', body) and all(
        ask(page, "GET", "/" + name.decode())[0] == 200 for name in re.findall(rb'(?:src|href)="([^"]+)"', body))
    assert ask(page, "GET", "/", Host="localhost")[0] == 200


@pytest.mark.parametrize("host", ["evil.example", "evil.example:80", "192.168.1.5", "0.0.0.0", "127.0.0.1.evil.example", "x.localhost", "", None])
def test_another_name_for_this_pc_is_refused(page, host):
    for method, path in (("GET", "/"), ("GET", "/api/setup"), ("POST", "/api/setup/check")):
        status, body, _ = ask(page, method, path, {}, **{**good(page), "Host": host, "Origin": f"http://{host}"})
        assert status == 403 and page.token.encode() not in body and b"models_dir" not in body


BAD = {"another site": {"Origin": "https://evil.example"}, "another program on this PC": {"Origin": "http://127.0.0.1:1"},
       "a sandboxed page": {"Origin": "null"}, "no origin": {"Origin": None}, "no token": {"X_Setup_Token": None},
       "a wrong token": {"X_Setup_Token": "x" * 43}, "a token that is not ASCII": {"X_Setup_Token": "\xe9"}}


@pytest.mark.parametrize("why", BAD)
def test_a_post_that_is_not_from_the_page_does_nothing(page, why, tmp_path):
    for action, given in (("begin", {"model": "qwen4/UD-IQ4_XS"}), ("start", {}), ("delete", {}), ("look", {"link": "a/b"})):
        assert ask(page, "POST", f"/api/setup/{action}", given, **{**good(page), **BAD[why]})[0] == 403
    assert page.setup.view()["state"] == "choose" and not (tmp_path / "models").exists()


def test_a_form_another_method_and_other_values_are_refused(page, tmp_path):
    begin, given = "/api/setup/begin", {"model": "qwen4/UD-IQ4_XS"}
    for kind in ("text/plain", "application/x-www-form-urlencoded", None):
        assert ask(page, "POST", begin, given, **{**good(page), "Content_Type": kind})[0] == 415
    assert ask(page, "GET", begin, **good(page))[0] == 404 and ask(page, "PUT", begin, given, **good(page))[0] == 501
    for body in (b"no json", [], {}, {"model": 5}, {**given, "repo": "evil/model"}, {**given, "models_dir": "/tmp"}):
        assert ask(page, "POST", begin, body, **good(page))[0] == 400
    assert ask(page, "POST", begin, b"x" * (setup_page.BODY_MAX + 1), **good(page))[0] == 413
    assert ask(page, "POST", begin, None, **{**good(page), "Content-Length": "-1"})[0] == 413
    for name in ("https://evil.example/m.gguf", "../../etc/passwd"):
        assert ask(page, "POST", begin, {"model": name}, **good(page))[0] == 409
    for name in ("close", "wait", "launch_command", "_start", "", "../check"):
        assert ask(page, "POST", "/api/setup/" + name, {}, **good(page))[0] == 404
    for path in ("/web/../setup.py", "/web/setup.html", "/web/%2e%2e/setup.py", "/fonts/../app.css", "/etc/passwd"):
        assert ask(page, "GET", path)[0] == 404
    assert page.setup.view()["state"] == "choose" and not (tmp_path / "models").exists()


def test_the_whole_way_and_only_checked_values(page, tmp_path):
    def post(action, given):
        status, body, _ = ask(page, "POST", "/api/setup/" + action, given, **good(page))
        return status, json.loads(body)
    assert post("begin", {"model": "qwen4/UD-IQ4_XS"})[0] == 200
    arrive(page.setup, "settings")
    (tmp_path / "basalt_config.json").write_text("mine")
    save = {"preset": "recommended", "changes": {"port": free()}, "existing": None, "chats": None}
    for changes in ({"model": "/etc/passwd"}, {"engine-bin": "/bin/sh"}, {"port": "80; rm"}, {"max-context": None}):
        assert post("save", {**save, "changes": changes})[0] == 409
    assert post("save", {**save, "chats": "/etc"})[0] == 400 and post("save", {**save, "chats": {"drive": "/etc", "gib": "16"}})[0] == 409
    status, answer = post("save", save)
    assert status == 409 and answer["exists"] and (tmp_path / "basalt_config.json").read_text() == "mine"
    assert post("save", {**save, "existing": "/tmp/x"})[1]["exists"]            # an answer it does not know is no answer
    assert post("save", {**save, "existing": "beside"})[1]["state"] == "ready" and (tmp_path / "basalt_config.json").read_text() == "mine"
    assert post("start", {})[1]["state"] == "start"
    arrive(page.setup, "running")
    assert post("back", {})[0] == 409
    page.setup.close()


def test_the_answer_about_the_drafter(drafts):  # noqa: F811
    p = setup_page.Page(drafts)
    try:
        right = {"use": "code", "drafts": True, "pictures": False}
        for given in ({"use": "code"}, {**right, "drafts": "yes"}, {**right, "drafts": 1}, {**right, "use": ["code"]}, {**right, "pictures": None}):
            assert ask(p, "POST", "/api/setup/answer", given, **good(p))[0] == 400
        for given in ({**right, "use": "/etc/passwd"}, {**right, "pictures": True}):            # this model reads none
            assert ask(p, "POST", "/api/setup/answer", given, **good(p))[0] == 409 and drafts.view()["state"] == "use"
        assert ask(p, "POST", "/api/setup/answer", right, **good(p))[0] == 200
        arrive(drafts, "settings")
    finally:
        p.close()


def test_a_closed_page_stops_nothing_and_a_second_tab_starts_nothing(page, tmp_path):
    (tmp_path / "wait").touch()                                                 # the conversion hangs until it is stopped
    assert ask(page, "POST", "/api/setup/begin", {"model": "qwen4/UD-IQ4_XS"}, **good(page))[0] == 200
    c = http.client.HTTPConnection("127.0.0.1", page.port, timeout=10)          # a page that goes away before its answer
    c.request("GET", "/api/setup")
    c.close()
    assert ask(page, "GET", "/")[0] == 200 and page.setup.busy()                # and one that is loaded again
    for action, given in (("begin", {"model": "qwen4/UD-IQ4_XS"}), ("check", {}), ("back", {}), ("start", {})):
        assert ask(page, "POST", "/api/setup/" + action, given, **good(page))[0] == 409
    page.seen = time.monotonic() - setup_page.IDLE_S - 1
    assert page.setup.busy() and not page.idle()                                # no page open: the work still goes on
    assert ask(page, "POST", "/api/setup/cancel", {}, **good(page))[0] == 200
    assert page.setup.view()["state"] == "choose" and page.idle()


def test_it_ends_when_nobody_needs_it(pc, monkeypatch, capsys):  # noqa: F811
    monkeypatch.setattr(setup_page, "IDLE_S", 0)
    opened = []
    pc.check()
    pc.wait(30)
    monkeypatch.setattr(pc, "check", lambda: None)
    assert setup_page.run(pc, opened.append) == 0
    assert opened[0].startswith("http://127.0.0.1:") and opened[0] in capsys.readouterr().out
