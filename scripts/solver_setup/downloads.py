# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Download a file and check it against its SHA-256 value."""

from __future__ import annotations

import hashlib
import os
import shutil
import ssl
import urllib.error
import urllib.request
from pathlib import Path


def ssl_context() -> ssl.SSLContext:
    """Use the system CA store, falling back to pip's certifi bundle on standalone Pythons."""
    context = ssl.create_default_context()
    if not context.get_ca_certs():
        try:
            from pip._vendor import certifi

            context.load_verify_locations(certifi.where())
        except Exception:
            pass
    return context


class DownloadError(SystemExit):
    """A file is not available at its address, or is not the expected one."""


def matches(path: Path, expected_sha256: str) -> bool:
    return _sha256(path) == expected_sha256.lower()


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(url: str, target: Path, expected_sha256: str | None) -> None:
    """Fetch *url* to *target*, which appears only once complete and verified."""
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"  -> downloading {url}")
    request = urllib.request.Request(
        url, headers={"User-Agent": "PyLCSS-install-solvers/1.0 (+https://github.com/)"})
    partial = target.with_name(target.name + ".part")
    try:
        with urllib.request.urlopen(request, timeout=60, context=ssl_context()) as response, open(partial, "wb") as out:
            shutil.copyfileobj(response, out, 1024 * 1024)
            size = response.headers.get("Content-Length")
        received = partial.stat().st_size
        if size is not None and int(size) != received:
            raise DownloadError(
                f"Download interrupted: received {received} of {size} bytes from {url}. "
                "Run the same command again.")
        actual = _sha256(partial)
        if expected_sha256 is None:
            print(f"  ! no SHA-256 value to check against. The file has {actual}")
        elif actual != expected_sha256.lower():
            raise DownloadError(
                f"SHA-256 mismatch for {target.name}: expected {expected_sha256}, got {actual}. "
                "The file was deleted.")
        os.replace(partial, target)
    except urllib.error.HTTPError as error:
        raise DownloadError(
            f"\nDownload failed: HTTP {error.code} for {url}\n"
            "The file may have a new name. Look up the address and the SHA-256 "
            "value on the project page (dhondt.de for CalculiX, "
            "github.com/OpenCourant/OpenCourant/releases for OpenCourant), and "
            "run the command again with --url-override <address> --sha256 <value>.") from error
    except OSError as error:  # URLError, time-outs, a lost connection, a full disk
        reason = getattr(error, "reason", None) or error
        raise DownloadError(
            f"\nDownload failed: {reason}\n  {url}\n"
            "Check the internet connection, the proxy settings and the free "
            "disk space, then run the same command again.") from error
    finally:
        partial.unlink(missing_ok=True)
