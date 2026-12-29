# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""What all steps of the setup use: errors, the log, running programs and downloads."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import shutil
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.request

LINUX = sys.platform == "linux"
SYSTEM = "linux-x86_64" if LINUX else "macos-arm64"


class SetupError(Exception):
    """Setup cannot go on; the text is for the user."""


@contextmanager
def step(name: str) -> Iterator[None]:
    print(f"{name}...", flush=True)
    yield


class Log:
    """The output of all programs that setup runs, in one file."""

    def __init__(self, root: Path) -> None:
        folder = root / "install" / "logs"
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / time.strftime("setup-%Y%m%d-%H%M%S.log")

    def write(self, text: str) -> None:
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(text)

    def run(self, command: list, failure: str, *, check: bool = True, **environment: str) -> str:
        """Run a program and return its output. The terminal shows the current line of it."""
        command = [str(part) for part in command]
        self.write(f"\n$ {' '.join(command)}\n")
        lines = []
        with subprocess.Popen(
            command, env=clean_environment(**environment), stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
        ) as process:
            for line in process.stdout:
                lines.append(line)
                self.write(line)
                _show_progress(line.strip())
        _show_progress("")
        if check and process.returncode != 0:
            last = "".join(lines[-12:]).rstrip()
            raise SetupError(f"{last}\n\n{failure}\nDetails: {self.path}")
        return "".join(lines)


def _show_progress(line: str) -> None:
    if sys.stdout.isatty():
        width = shutil.get_terminal_size().columns - 3
        print(f"\r\033[K  {line[:width]}" if line else "\r\033[K", end="", flush=True)


def clean_environment(**changes: str) -> dict[str, str]:
    """The environment without settings of another Python, such as an active conda environment."""
    kept = {name: value for name, value in os.environ.items()
            if not name.startswith(("PYTHON", "CONDA", "MAMBA")) and name not in ("PIP_TARGET", "PIP_PREFIX")}
    # Python 3.12 of the system has its packages for this user in the same folder.
    return {**kept, "PYTHONNOUSERSITE": "1", "PIP_USER": "0", "PIP_REQUIRE_VIRTUALENV": "0", **changes}


def matches(path: Path, sha256: str) -> bool:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == sha256


def download(url: str, target: Path, sha256: str) -> None:
    """Fetch *url* to *target* and check it, unless it is already there."""
    if target.is_file() and matches(target, sha256):
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "PyLCSS-Setup"})
    try:
        with (urllib.request.urlopen(request, timeout=60, context=_certificates()) as response,
              target.open("wb") as output):
            shutil.copyfileobj(response, output, 1024 * 1024)
    except (OSError, urllib.error.URLError) as error:
        raise SetupError(f"{url} could not be downloaded: {error}\n"
                         "Check the internet connection and run setup again.") from error
    if not matches(target, sha256):
        target.unlink()
        raise SetupError(f"{url} is not the expected file. Its SHA-256 value is different.")


def _certificates() -> ssl.SSLContext:
    """The bundled Python does not find the certificates of every system, but pip has its own."""
    context = ssl.create_default_context()
    if not context.get_ca_certs():
        from pip._vendor import certifi

        context.load_verify_locations(certifi.where())
    return context
