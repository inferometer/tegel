"""The `inferometer` client `tegel bench` runs: finding it, and fetching its release when the user agrees.

A client in the PATH or beside the binary is the user's own and is used as it is. Tegel's own copies are the bundled one of a
release archive (bin/inferometer-VERSION/) and the fetched ones (inferometer/VERSION/ in the server's cache folder); the newest
goes first. A download comes over https from the project's releases, is checked against the release's checksum file and is
renamed into place only once it is complete. The standard library alone: the release packer uses this module too."""
from __future__ import annotations

import contextlib
import hashlib
import http.client
import io
import json
import os
import platform
import re
import shutil
import tarfile
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

PAGE = "https://inferometer.fyi/download/"
PROJECT = "github.com/inferometer/inferometer"
LATEST = "https://api.github.com/repos/inferometer/inferometer/releases/latest"
DOWNLOADS = f"https://{PROJECT}/releases/download"
SCHEMES = ("https",)                        # what a request and each of its redirects may use
CHECKSUMS = "checksums.txt"
PLATFORMS = {"linux-x64": "linux_amd64.tar.gz", "linux-arm64": "linux_arm64.tar.gz", "windows-x64": "windows_amd64.zip"}
PROGRAMS = ("inferometer", "ibgpu")         # the client and the helper it looks for beside itself (card and link speeds)
PAPERS = ("LICENSE", "THIRD_PARTY_NOTICES.md")
LOOK_S, FETCH_S = 3, 30                     # seconds without an answer: the look for a newer release, a download
MAX_TEXT, MAX_FILE = 4 << 20, 512 << 20     # bytes: a release's description or checksum file, an archive or a file in it
VERSION = re.compile(r"\d+\.\d+\.\d+")


class ClientError(Exception):
    """Why there is no client to run, in words for the user."""


class Offline(ClientError):
    """The release could not be asked for: no connection, no answer."""


@dataclass(frozen=True)
class Release:
    version: str
    archive: str                            # the archive's file name for this system
    size: int | None = None                 # bytes, as the release page says


def order(version: str) -> tuple[int, ...]:
    return tuple(int(n) for n in version.split("."))


def this_platform() -> str | None:
    system = {"Linux": "linux", "Windows": "windows"}.get(platform.system())
    machine = {"x86_64": "x64", "amd64": "x64", "aarch64": "arm64", "arm64": "arm64"}.get(platform.machine().lower())
    name = f"{system}-{machine}"
    return name if name in PLATFORMS else None


def program(name: str, platform_name: str) -> str:
    return name + (".exe" if platform_name.startswith("windows") else "")


def archive_name(version: str, platform_name: str) -> str:
    return f"inferometer_{version}_{PLATFORMS[platform_name]}"


def installed(engine_bin: str) -> str | None:
    """The user's own client: in the PATH, else beside the binary."""
    beside = Path(engine_bin).with_name(program("inferometer", this_platform() or ""))
    return shutil.which("inferometer") or (str(beside) if beside.is_file() and os.access(beside, os.X_OK) else None)


def fetched_root() -> Path:
    from serve.engine.modelfile import cache_root
    return cache_root() / "inferometer"


def own_copy(engine_bin: str) -> tuple[str, str] | None:
    """(version, path) of the newest of Tegel's own copies, the fetched and the bundled."""
    found = [(p.name, p) for p in fetched_root().glob("*")]
    found += [(p.name.removeprefix("inferometer-"), p) for p in Path(engine_bin).parent.glob("inferometer-*")]
    exe = program("inferometer", this_platform() or "")
    usable = [(v, str(p / exe)) for v, p in found if VERSION.fullmatch(v) and (p / exe).is_file()]
    return max(usable, key=lambda c: order(c[0]), default=None)


class _Redirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_scheme(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def check_scheme(url: str) -> None:
    if url.partition(":")[0].lower() not in SCHEMES:
        raise ClientError(f"the download of Inferometer was sent to an address without https: stopped. Get it from {PAGE}")


def read_url(url: str, out, limit: int, timeout: float) -> int:
    """Copies what `url` answers to `out` and returns the bytes. The request names no user, machine or version."""
    check_scheme(url)
    req = urllib.request.Request(url, headers={"User-Agent": "tegel"})
    done = 0
    try:
        with urllib.request.build_opener(_Redirects).open(req, timeout=timeout) as r:
            while block := r.read(1 << 16):
                done += len(block)
                if done > limit:
                    raise ClientError(f"the download of Inferometer is larger than it should be: stopped. Get it from {PAGE}")
                out.write(block)
    except (OSError, ValueError, EOFError) as e:        # URLError, HTTPError and a time-out are OSErrors
        raise Offline(f"Inferometer could not be downloaded ({getattr(e, 'reason', None) or e})") from None
    except http.client.HTTPException as e:
        raise Offline(f"the download of Inferometer broke off ({type(e).__name__})") from None
    return done


def read_text(url: str, timeout: float) -> str:
    out = io.BytesIO()
    read_url(url, out, MAX_TEXT, timeout)
    return out.getvalue().decode("utf-8", "replace")


def latest(platform_name: str, timeout: float = FETCH_S) -> Release:
    """The newest published release, from GitHub's own description of it."""
    try:
        doc = json.loads(read_text(LATEST, timeout))
        version = doc["tag_name"].removeprefix("v")
        sizes = {a["name"]: int(a["size"]) for a in doc["assets"]}
    except (ValueError, KeyError, TypeError, AttributeError):
        raise Offline("the answer about Inferometer's newest release could not be read") from None
    if not VERSION.fullmatch(version) or archive_name(version, platform_name) not in sizes:
        raise Offline(f"Inferometer's newest release ({version[:40]!r}) has no archive for {platform_name}")
    archive = archive_name(version, platform_name)
    return Release(version, archive, sizes[archive])


def published_sum(release: Release) -> str:
    """The archive's SHA-256 as the release's checksum file has it."""
    for line in read_text(f"{DOWNLOADS}/v{release.version}/{CHECKSUMS}", FETCH_S).splitlines():
        words = line.split()
        if len(words) == 2 and words[1].lstrip("*") == release.archive and re.fullmatch(r"[0-9a-fA-F]{64}", words[0]):
            return words[0].lower()
    raise ClientError(f"the checksum file of Inferometer {release.version} does not name {release.archive}: nothing was "
                      f"installed. Get it from {PAGE}")


def unpack(archive: Path, into: Path, platform_name: str) -> None:
    """Writes the client's own files out of the archive, flat, and nothing else of it. An archive with a path that leads
    outside the folder, or without the client as a plain file, is refused."""
    wanted = [program(p, platform_name) for p in PROGRAMS] + list(PAPERS)
    with contextlib.ExitStack() as stack:
        if archive.name.endswith(".zip"):
            z = stack.enter_context(zipfile.ZipFile(archive))
            entries = [(i.filename, (i.external_attr >> 28) in (0, 8) and not i.is_dir(), i.file_size, lambda i=i: z.open(i))
                       for i in z.infolist()]
        else:
            t = stack.enter_context(tarfile.open(archive, "r:gz"))
            entries = [(m.name, m.isreg(), m.size, lambda m=m: t.extractfile(m)) for m in t]
        for name, plain, size, opened in entries:
            parts = re.split(r"[/\\]", name)
            if ".." in parts or not parts[0] or ":" in name:
                raise ClientError(f"the archive of Inferometer holds a path outside its folder: nothing was installed. Get it from {PAGE}")
            if name not in wanted or not plain or size > MAX_FILE:
                continue
            with opened() as src, open(into / name, "wb") as dst:
                shutil.copyfileobj(src, dst)
            (into / name).chmod(0o644 if name in PAPERS else 0o755)
    if not (into / wanted[0]).is_file():
        raise ClientError(f"the archive of Inferometer has no {wanted[0]}: nothing was installed. Get it from {PAGE}")


def fetch(release: Release, platform_name: str, folder: Path, sha256: str | None = None) -> str:
    """The client's path in `folder`, made whole or not at all. `sha256`: a pinned sum instead of the release's own."""
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".fetch-", dir=folder.parent) as tmp:
        want = sha256 or published_sum(release)
        archive = Path(tmp) / release.archive
        with open(archive, "wb") as f:
            read_url(f"{DOWNLOADS}/v{release.version}/{release.archive}", f, MAX_FILE, FETCH_S)
        with open(archive, "rb") as f:
            have = hashlib.file_digest(f, "sha256").hexdigest()
        if have != want:
            raise ClientError(f"the download of Inferometer {release.version} does not match its checksum: it was deleted. "
                              f"Try again, or get it from {PAGE}")
        made = Path(tmp) / "client"
        made.mkdir()
        try:
            unpack(archive, made, platform_name)
        except (tarfile.TarError, zipfile.BadZipFile, EOFError, OSError) as e:
            raise ClientError(f"the archive of Inferometer cannot be unpacked ({e}): nothing was installed. Get it from {PAGE}") from None
        try:
            os.replace(made, folder)
        except OSError:                             # another bench put the same version there meanwhile
            if not (folder / program("inferometer", platform_name)).is_file():
                raise ClientError(f"{folder} cannot be written: Inferometer was not installed. Get it from {PAGE}") from None
    return str(folder / program("inferometer", platform_name))


def missing() -> ClientError:
    return ClientError(f"the benchmark client inferometer is not here. Get it from {PAGE} and put it in your PATH, or let Tegel "
                       "download it: run this command in a terminal and answer the question, or add --fetch-client")


def client_for(engine_bin: str, ask, allowed: bool, say) -> str:
    """The client to run. `ask(question)` puts a yes/no question, None where nobody can answer; `allowed`: --fetch-client,
    the answer yes to each. ClientError when there is none."""
    if mine := installed(engine_bin):
        return mine
    own, system = own_copy(engine_bin), this_platform()
    if system is None:
        if own:
            return own[1]
        raise ClientError(f"the benchmark client inferometer has no build for this system. See {PAGE}")
    if ask is None and not allowed:
        if own:
            return own[1]
        raise missing()
    try:
        release = latest(system, LOOK_S if own else FETCH_S)
    except Offline as e:
        if own:
            return own[1]
        raise ClientError(f"{e}. Get it from {PAGE} and put it in your PATH") from None
    if own and order(release.version) <= order(own[0]):
        return own[1]
    size = f"{release.size / 1e6:.1f} MB"
    news = f"Inferometer {release.version} is out, this is {own[0]}. " if own else ""
    if not allowed and not ask(f"{news}Download Inferometer {release.version} ({size}) from {PROJECT}?"):
        if own:
            return own[1]
        raise missing()
    say(f"downloading Inferometer {release.version} ({size}) from {PROJECT}")
    try:
        path = fetch(release, system, fetched_root() / release.version)
    except Offline as e:
        if own:
            say(f"warning: {e}: going on with {own[0]}")
            return own[1]
        raise ClientError(f"{e}. Get it from {PAGE} and put it in your PATH") from None
    say(f"Inferometer {release.version} is in {Path(path).parent}")
    return path
