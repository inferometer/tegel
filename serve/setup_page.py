"""The guided setup as a page: the steps of serve/setup.py over HTTP, for this PC's own browser alone.

It downloads files and starts programs, so another website must not reach it. It listens on 127.0.0.1, answers only to a loopback name in
Host (a site whose name points here is refused), and acts only on a POST that comes from its own origin with the token that stands in
the page. A request names a model or a preset of the table and a few checked values: never a path, an address or a command. The one exception is
`look`: of its text only the names in a huggingface.co link are used (serve/setup_link.py)."""
from __future__ import annotations

import hmac
import json
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler

from serve import ROOT, security
from serve.setup import RUNNING, ConfigExists, Setup, SetupError

WEB = ROOT / "serve" / "web"
FILES = {"/web/app.css": "text/css; charset=utf-8", "/web/setup.css": "text/css; charset=utf-8", "/web/setup.js": "text/javascript; charset=utf-8",
         "/web/favicon.svg": "image/svg+xml", "/web/mark.svg": "image/svg+xml", "/fonts/geist-latin-wght.woff2": "font/woff2",
         "/fonts/geist-mono-latin-wght.woff2": "font/woff2"}
ACTIONS = {"check": {}, "begin": {"model": str}, "retry": {}, "cancel": {}, "back": {}, "look": {"link": str}, "delete": {},
           "answer": {"use": str, "drafts": bool, "pictures": bool}, "save": {"preset": str, "changes": dict, "existing": (str, type(None)), "chats": (dict, type(None))}, "start": {}}
POLICY = "default-src 'none'; script-src 'self'; style-src 'self'; font-src 'self'; img-src 'self'; connect-src 'self'; " \
         "form-action 'none'; base-uri 'none'; frame-ancestors 'none'"
BODY_MAX = 16 << 10
IDLE_S = 600                                # with no page open and nothing running the setup ends after so long


class Refused(Exception):
    def __init__(self, code: int, text: str):
        super().__init__(text)
        self.code = code


class Page:
    """One setup and its listener. The lock keeps two tabs from acting at once."""

    def __init__(self, setup: Setup):
        from serve.handler import Server
        self.setup, self.token, self.lock, self.seen = setup, secrets.token_urlsafe(32), threading.Lock(), time.monotonic()
        setup.web = True
        self.httpd = Server(("127.0.0.1", 0), handler(self))
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}/"
        threading.Thread(target=self.httpd.serve_forever, name="setup-page", daemon=True).start()

    def act(self, name: str, given: dict) -> dict:
        with self.lock:
            if name == "delete":
                self.setup.delete_sources()
            else:
                getattr(self.setup, name)(*given.values())
            return self.setup.view()

    def view(self) -> dict:
        self.seen = time.monotonic()
        with self.lock:
            return self.setup.view()

    def idle(self) -> bool:
        return time.monotonic() - self.seen > IDLE_S and not self.setup.busy() and self.setup.state != RUNNING

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


def handler(page: Page):
    class Handler(BaseHTTPRequestHandler):
        timeout = 20
        server_version, sys_version = "tegel-setup", ""

        def log_message(self, *_args):
            pass

        def do_GET(self):
            self._answer(self._get)

        def do_POST(self):
            self._answer(self._post)

        def _answer(self, work):
            try:
                body = self._body()                         # read before any refusal: closing with unread bytes loses the answer
                self._own_host()
                work(body)
            except Refused as e:
                self._json(e.code, {"error": str(e)})
            except ConfigExists as e:
                self._json(409, {"error": str(e), "exists": True})
            except SetupError as e:
                self._json(409, {"error": str(e)})

        def _body(self) -> bytes:
            length = self.headers.get("Content-Length", "0")
            if self.headers.get("Transfer-Encoding") or not (length.isascii() and length.isdecimal()) or int(length) > BODY_MAX:
                raise Refused(413, "the request body is too large or has no length")
            return self.rfile.read(int(length))

        def _own_host(self) -> None:
            hosts = self.headers.get_all("Host") or []
            if len(hosts) != 1 or security.host_name(hosts[0]) not in security.LOOPBACK_NAMES:
                raise Refused(403, "this page answers only on this PC")

        def _get(self, _body: bytes) -> None:
            path = self.path.split("?")[0]
            if path == "/":
                html = (WEB / "setup.html").read_text(encoding="utf-8").replace("{{token}}", page.token)
                self._send(200, "text/html; charset=utf-8", html.encode())
            elif path == "/api/setup":
                self._json(200, page.view())
            elif path in FILES:
                self._send(200, FILES[path], (WEB / path.removeprefix("/web/").lstrip("/")).read_bytes())
            else:
                raise Refused(404, "not found")

        def _post(self, body: bytes) -> None:
            if not security.page_origin(self.headers.get("Origin"), self.headers["Host"], (), page.port):
                raise Refused(403, "only the setup's own page may do this")
            if not hmac.compare_digest(self.headers.get("X-Setup-Token", "").encode(), page.token.encode()):
                raise Refused(403, "this page is from an earlier start of the setup: load it again")
            if self.headers.get_content_type() != "application/json":
                raise Refused(415, "the request must be JSON")
            name = self.path.removeprefix("/api/setup/")
            if name not in ACTIONS or name == self.path:
                raise Refused(404, "not found")
            try:
                given = json.loads(body)
            except ValueError:
                raise Refused(400, "the request is not JSON") from None
            wanted = ACTIONS[name]
            if not isinstance(given, dict) or given.keys() != wanted.keys() or not all(isinstance(given[k], t) for k, t in wanted.items()):
                raise Refused(400, "the request does not have the values of this step")
            self._json(200, page.act(name, {k: given[k] for k in wanted}))

        def _json(self, code: int, doc: dict) -> None:
            self._send(code, "application/json", json.dumps(doc, ensure_ascii=False).encode())

        def _send(self, code: int, kind: str, body: bytes) -> None:
            self.send_response(code)
            for name, value in (("Content-Type", kind), ("Content-Length", str(len(body))), ("Cache-Control", "no-store"),
                                ("Content-Security-Policy", POLICY), ("X-Content-Type-Options", "nosniff"), ("Referrer-Policy", "no-referrer")):
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)
    return Handler


def run(setup: Setup, open_page) -> int:
    """Shows the page and stays until the server it started has ended, or nobody needs it any more."""
    page = Page(setup)
    setup.check()
    print(f"Tegel setup: {page.url}\nCtrl+C here ends it.", flush=True)
    open_page(page.url)
    try:
        while not page.idle():
            time.sleep(0.5)
            if setup.state == RUNNING and (code := setup.server.poll()) is not None:
                return code
        print("Nobody has the page open: the setup has ended. Start it again to go on.", flush=True)
        return 0
    finally:
        page.close()
