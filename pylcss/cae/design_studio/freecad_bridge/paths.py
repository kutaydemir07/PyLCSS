# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Locate FreeCAD through explicit paths, solver config, environment, and PATH."""

from __future__ import annotations

import platform
import re
from pathlib import Path
from typing import Optional

from pylcss.cae.solver_backends.execution import resolve_executable

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent
_USER_DATA_ROOT = _REPO_ROOT / "data_freecad"


# Default install locations probed in addition to env / config.
_WIN_PROGRAM_FILES = Path(r"C:\Program Files")
_LINUX_INSTALL_CANDIDATES = [
    "/usr/bin/freecad",
    "/usr/local/bin/freecad",
    "/opt/freecad/bin/FreeCAD",
]
_MAC_INSTALL_CANDIDATES = [
    "/Applications/FreeCAD.app/Contents/MacOS/FreeCAD",
]


def _windows_installs(program: str) -> list[str]:
    """*program* in the folders of the FreeCAD setup, the newest version first.

    The folder is named after the version, such as ``FreeCAD 26.3``.
    """
    folders = sorted(
        _WIN_PROGRAM_FILES.glob("FreeCAD*"),
        key=lambda folder: [int(number) for number in re.findall(r"\d+", folder.name)],
        reverse=True,
    )
    return [str(folder / "bin" / program) for folder in folders]


def _platform_candidates() -> list[str]:
    sysname = platform.system()
    if sysname == "Windows":
        return _windows_installs("FreeCAD.exe") + ["FreeCAD.exe"]
    if sysname == "Linux":
        return _LINUX_INSTALL_CANDIDATES + ["freecad", "FreeCAD"]
    if sysname == "Darwin":
        return _MAC_INSTALL_CANDIDATES + ["freecad"]
    return ["freecad"]


def find_freecad_executable(explicit: Optional[str] = None) -> Optional[str]:
    """Return the path to FreeCAD's main GUI executable, or ``None`` if not
    installed.

    Lookup order:
      1. ``explicit`` argument (e.g. a value pulled off a node property)
      2. ``solver_paths.json`` written by ``scripts/install_solvers.py``
      3. ``PYLCSS_FREECAD_EXE`` env var
      4. Platform-default install paths + ``PATH``
    """
    return resolve_executable(
        explicit=explicit,
        env_vars=("PYLCSS_FREECAD_EXE",),
        candidates=_platform_candidates(),
    )


def find_freecad_cmd(explicit: Optional[str] = None) -> Optional[str]:
    """Find the console executable, including beside a configured GUI executable."""
    gui = find_freecad_executable()
    companion_names = (
        ["FreeCADCmd.exe"]
        if platform.system() == "Windows"
        else ["FreeCADCmd", "freecadcmd"]
    )
    companions = (
        [str(Path(gui).parent / name) for name in companion_names] if gui else []
    )
    return resolve_executable(
        explicit=explicit,
        env_vars=("PYLCSS_FREECAD_CMD",),
        candidates=[
            *companions,
            *_windows_installs("FreeCADCmd.exe"),
            *companion_names,
        ],
    )


def freecad_console_command() -> Optional[list[str]]:
    """Return a console invocation, adding the GUI's console flag when needed."""
    cmd = find_freecad_cmd()
    if cmd:
        return [cmd]
    gui = find_freecad_executable()
    return [gui, "--console"] if gui else None


def freecad_data_dir(create: bool = True) -> Path:
    """Folder of the ``.FCStd`` files that PyLCSS creates, named by the part. It is created when it
    is first needed.
    """
    if create:
        _USER_DATA_ROOT.mkdir(parents=True, exist_ok=True)
    return _USER_DATA_ROOT
