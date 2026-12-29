# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""PyLCSS, a program for engineering design, simulation and optimization."""

import re as _re
from importlib import metadata as _metadata
from pathlib import Path as _Path

from ._compat import install as _install_legacy_imports


def _read_version() -> str:
    """Return the version from pyproject.toml, the only place that defines it.

    The Windows setup and a source checkout keep that file beside the package. A
    pip installation has the same value in its metadata.
    """
    project_file = _Path(__file__).resolve().parent.parent / "pyproject.toml"
    try:
        project = project_file.read_text(encoding="utf-8")
    except OSError:
        project = ""
    if 'name = "pylcss"' in project:
        match = _re.search(r'^version\s*=\s*"([^"]+)"', project, _re.MULTILINE)
        if match:
            return match.group(1)
    try:
        return _metadata.version("pylcss")
    except _metadata.PackageNotFoundError:
        return "0+unknown"


__version__ = _read_version()

_install_legacy_imports()
