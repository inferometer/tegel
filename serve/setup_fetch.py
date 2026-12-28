"""One file of a model from Hugging Face: goes on where it stopped, and gets its name only when its SHA-256 is right.

An unfinished file is NAME.part. A file that already has the name is hashed too, so what `fetch` leaves behind is always the pinned
file, whoever put it there."""
from __future__ import annotations

import hashlib
import http.client
import os
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HUB = "https://huggingface.co"
BLOCK = 1 << 20
ANSWER_S = 30                               # seconds without a byte before a connection counts as lost
PAUSES_S = (1, 3, 10, 30, 60)               # before each new try that follows one without a single new byte
HEAD_MAX, HEAD_STEP = 40 << 20, 4 << 20     # a GGUF header has up to 20 MB, nearly all of it the tokenizer
LOST = (urllib.error.URLError, http.client.HTTPException, ssl.SSLError, ConnectionError, TimeoutError)
NOT_OPEN = ("this repository is private, asks for a login first, or does not exist: setup cannot download from it. By hand: log in on its "
            "page, download the GGUF files and convert them as docs/install.md says")


class FetchError(Exception):
    """Why there is no file, in words for the user."""


class Stopped(Exception):
    """The user stopped it; what was downloaded stays."""


def allowed(url: str) -> bool:
    """Whether a download may be sent on to this address: Hugging Face's own servers, over https."""
    try:
        parts = urllib.parse.urlsplit(url)
        host, port = parts.hostname or "", parts.port
    except ValueError:
        return False
    return url.startswith(HUB + "/") or (parts.scheme == "https" and "@" not in parts.netloc and port in (None, 443)
                                         and (host == "huggingface.co" or host.endswith((".huggingface.co", ".hf.co"))))


class _Redirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not allowed(newurl):
            raise FetchError("Hugging Face sent the download on to a server that is not its own: stopped")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open(url: str, have: str = ""):
    """An answer of Hugging Face, for the bytes `have` ("5-9") or for all. HTTPError and the errors of LOST are the caller's."""
    request = urllib.request.Request(url, headers={"User-Agent": "tegel", **({"Range": f"bytes={have}"} if have else {})})
    return urllib.request.build_opener(_Redirects).open(request, timeout=ANSWER_S)


def _refusal(e: urllib.error.HTTPError, url: str) -> FetchError:
    if e.code in (401, 403):
        return FetchError(NOT_OPEN)
    return FetchError(f"Hugging Face answered {e.code} ({e.reason}) for {url}")


def read(url: str, limit: int, have: str = "") -> bytes:
    """A short answer in one piece: all of it, at most `limit` bytes, or the range `have`."""
    try:
        with _open(url, have) as r:
            if have and r.status != 206:
                raise FetchError("the server does not send a part of a file")
            data = r.read(limit + 1)
    except urllib.error.HTTPError as e:
        raise _refusal(e, url) from None
    except LOST:
        raise FetchError("Hugging Face cannot be reached: check the internet connection, then try again") from None
    if len(data) > limit:
        raise FetchError(f"the answer to {url} is too long")
    return data


class Head:
    """The beginning of a file on Hugging Face as a file object: gets as much as is read, and never more than HEAD_MAX."""

    def __init__(self, url: str, size: int, stop):
        self.url, self.size, self.stop, self.at, self.data = url, size, stop, 0, bytearray()

    def read(self, n: int) -> bytes:
        if self.at + n > min(self.size, HEAD_MAX):
            raise FetchError("it is no GGUF file that Tegel can read: its header is broken or too long")
        while len(self.data) < self.at + n:
            if self.stop():
                raise Stopped
            first, last = len(self.data), min(len(self.data) + HEAD_STEP, self.size) - 1
            got = read(self.url, last - first + 1, f"{first}-{last}")
            if not got:
                raise FetchError("the server sent nothing: try again")
            self.data += got
        self.at += n
        return bytes(self.data[self.at - n:self.at])

    def tell(self) -> int:
        return self.at


def address(source: dict, file: dict) -> str:
    return f"{HUB}/{source['repo']}/resolve/{source['revision']}/{urllib.parse.quote(file['path'])}"


def part_of(path: Path) -> Path:
    return path.with_name(path.name + ".part")


def missing_bytes(path: Path, size: int) -> int:
    """What is still to download of a file, by what the disk shows."""
    if path.is_file() and path.stat().st_size == size:
        return 0
    part = part_of(path)
    return max(0, size - (part.stat().st_size if part.is_file() else 0))


def hash_into(sha, path: Path, step, stop) -> None:
    with open(path, "rb") as f:
        while block := f.read(8 * BLOCK):
            if stop():
                raise Stopped
            sha.update(block)
            step(len(block))


def _receive(url: str, out, sha, have: int, size: int, step, stop) -> int:
    """Appends what the server sends to `out` and returns the bytes the file now has. A lost connection just ends it."""
    try:
        with _open(url, f"{have}-" if have else "") as r:
            if have and r.status != 206:
                raise FetchError("the server cannot continue a download: delete the unfinished file and start again")
            while have < size and (block := r.read1(min(BLOCK, size - have))):
                if stop():
                    raise Stopped
                out.write(block)
                sha.update(block)
                have += len(block)
                step(len(block))
    except urllib.error.HTTPError as e:
        if e.code < 500 and e.code != 429:
            raise _refusal(e, url) from None
    except LOST:
        pass
    return have


def _wait(seconds: float, stop) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if stop():
            raise Stopped
        time.sleep(0.1)


def fetch(url: str, path: Path, size: int, sha256: str, checking, step, stop) -> None:
    """Makes `path` the file of this size and sum. `checking(bool)`: bytes counted from now on are read from the disk (True) or
    downloaded; `step(n)`: n bytes more; `stop()`: whether to end."""
    part = part_of(path)
    if path.is_file():
        if path.stat().st_size == size:
            sha = hashlib.sha256()
            checking(True)
            hash_into(sha, path, step, stop)
            if sha.hexdigest() == sha256:
                return
        raise FetchError(f"{path} is another file than the one to download: move it away or delete it, then try again")
    path.parent.mkdir(parents=True, exist_ok=True)
    sha, have = hashlib.sha256(), part.stat().st_size if part.is_file() else 0
    if have > size:
        raise FetchError(f"{part} is larger than the file to download: delete it, then try again")
    if have:
        checking(True)
        hash_into(sha, part, step, stop)
    checking(False)
    tries = 0
    with open(part, "ab") as out:
        while have < size:
            before = have
            have = _receive(url, out, sha, have, size, step, stop)
            tries = 0 if have > before else tries + 1
            if have < size:
                if tries > len(PAUSES_S):
                    raise FetchError("Hugging Face cannot be reached: check the internet connection, then try again. "
                                     "What was downloaded stays")
                _wait(PAUSES_S[max(0, tries - 1)], stop)
        out.flush()
        os.fsync(out.fileno())
    if sha.hexdigest() != sha256:
        part.unlink()
        raise FetchError(f"{path.name} arrived damaged (its checksum is wrong) and was deleted: try again")
    os.replace(part, path)
