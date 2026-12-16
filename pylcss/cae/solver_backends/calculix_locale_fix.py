# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Run CalculiX without the locale use-after-free of its Fortran runtime.

The Windows builds of CalculiX link libgfortran statically. Where the C
library has no ``uselocale`` (MinGW), libgfortran wraps every formatted
transfer in::

    old_locale = setlocale(LC_NUMERIC, NULL);
    setlocale(LC_NUMERIC, "C");
    ...                                    /* the transfer */
    setlocale(LC_NUMERIC, old_locale);

``old_locale`` is not copied. With the Universal CRT the second call frees
the string it points to, so the third call reads freed memory. When the heap
has given that page back to the system, CalculiX stops with an access
violation (0xC0000005) inside ``ucrtbase.dll``. Whether it does depends on
the heap layout, so the same deck fails in one run out of tens and then
passes. When the freed memory is still mapped, the restore reads stale bytes
instead.

The restore is not needed: a C program starts in the "C" locale and
CalculiX never leaves it, so the transfers only have to set "C". PyLCSS
therefore runs a copy of the executable in which that one call is replaced
by a no-op. The copy is made only when the machine code matches the pattern
exactly and the call goes to the same ``setlocale`` import that saves the
locale. Otherwise CalculiX runs unchanged. The original file is never
modified. Setting ``PYLCSS_CALCULIX_LOCALE_FIX=0`` turns the copy off.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import struct
import tempfile
import threading
from pathlib import Path

logger = logging.getLogger(__name__)

# mov rbx,[rip+old_locale]; mov ecx,LC_NUMERIC; mov rdx,[rbx]; call setlocale;
# mov rcx,rsi; mov qword [rbx],0
_RESTORE = re.compile(
    rb"\x48\x8b\x1d.{4}\xb9\x04\x00\x00\x00\x48\x8b\x13\xe8(.{4})\x48\x89\xf1\x48\xc7\x03\x00\x00\x00\x00",
    re.S,
)
_RESTORE_CALL_OFFSET = 15  # bytes from the start of the match to the call
# xor edx,edx; mov ecx,LC_NUMERIC; call setlocale   (old_locale = setlocale(LC_NUMERIC, NULL))
_SAVE = re.compile(rb"\x31\xd2\xb9\x04\x00\x00\x00\xe8(.{4})", re.S)
_SAVE_CALL_OFFSET = 7
_NOP5 = b"\x0f\x1f\x44\x00\x00"
_PATCH_TAG = "locale-fix-1"

_lock = threading.Lock()
_cache: dict[tuple[str, int, int], str] = {}


def _call_target(data: bytes | bytearray, call_offset: int) -> int:
    (rel,) = struct.unpack_from("<i", data, call_offset + 1)
    return call_offset + 5 + rel


def locale_restore_calls(data: bytes | bytearray) -> list[int]:
    """File offsets of the ``setlocale(LC_NUMERIC, old_locale)`` calls to remove.

    A call counts only when it reaches the same import thunk
    (``jmp [rip+x]``) as a ``setlocale(LC_NUMERIC, NULL)`` call that saves
    the locale. Calls and thunks are relative, so file offsets compare like
    addresses inside one section.
    """
    save_targets = {
        _call_target(data, m.start() + _SAVE_CALL_OFFSET) for m in _SAVE.finditer(data)
    }
    calls = []
    for match in _RESTORE.finditer(data):
        call = match.start() + _RESTORE_CALL_OFFSET
        target = _call_target(data, call)
        if target in save_targets and 0 <= target < len(data) - 1 and data[target:target + 2] == b"\xff\x25":
            calls.append(call)
    return calls


def patched_image(data: bytes) -> bytes | None:
    """The executable with the locale restore removed, or None when it does not match."""
    if data[:2] != b"MZ":
        return None
    calls = locale_restore_calls(data)
    if len(calls) != 1:
        return None
    image = bytearray(data)
    image[calls[0]:calls[0] + 5] = _NOP5
    return bytes(image)


def _cache_roots() -> list[Path]:
    from pylcss.cae.solver_backends.execution import _EXTERNAL_SOLVERS_ROOT

    return [_EXTERNAL_SOLVERS_ROOT / "patched", Path(tempfile.gettempdir()) / "pylcss-solvers"]


def _write_copy(image: bytes, digest: str, name: str) -> Path | None:
    for root in _cache_roots():
        target = root / f"{digest[:16]}-{_PATCH_TAG}" / name
        try:
            if target.is_file() and hashlib.sha256(target.read_bytes()).digest() == hashlib.sha256(image).digest():
                return target
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=target.parent)
            with os.fdopen(fd, "wb") as handle:
                handle.write(image)
            os.replace(tmp, target)
            return target
        except OSError:
            logger.debug("Could not write the patched CalculiX copy under %s.", root, exc_info=True)
    return None


def calculix_launch_path(executable: str | os.PathLike[str]) -> str:
    """Path to start CalculiX from: the fixed copy when the runtime has the bug.

    Keep the original executable's folder on PATH when starting the copy, so a
    dynamic build still finds its DLLs.
    """
    source = str(executable)
    if os.environ.get("PYLCSS_CALCULIX_LOCALE_FIX", "1").strip().lower() in {"0", "false", "no", "off"}:
        return source
    try:
        resolved = Path(source).resolve()
        stat = resolved.stat()
    except OSError:
        return source
    key = (str(resolved), stat.st_size, stat.st_mtime_ns)
    with _lock:
        cached = _cache.get(key)
        if cached is not None:
            return cached
        launch = source
        try:
            data = resolved.read_bytes()
        except OSError:
            data = b""
        image = patched_image(data) if data else None
        if image is not None:
            copy = _write_copy(image, hashlib.sha256(data).hexdigest(), resolved.name)
            if copy is not None:
                launch = str(copy)
                logger.info(
                    "CalculiX runs from %s: the copy of %s without the libgfortran "
                    "locale use-after-free.", copy, resolved,
                )
            else:
                logger.warning(
                    "CalculiX %s has the libgfortran locale use-after-free, and no folder "
                    "could take a fixed copy; it may stop with an access violation.", resolved,
                )
        _cache[key] = launch
        return launch
