# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""FreeCAD on Windows: run its installer, and find the program that it installed."""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path

from .releases import Release

_REGISTRY_FOLDERS = tuple(
    hive + view for hive in ("HKLM", "HKCU")
    for view in (r"\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall",
                 r"\SOFTWARE\Wow6432Node\Microsoft\Windows\CurrentVersion\Uninstall"))


def run_installer(release: Release, installer: Path) -> dict[str, str]:
    """Run the Windows installer, then return the programs that it installed."""
    print(f"[{release.name}] starting the installer: {installer}")
    print("  Windows asks for administrator rights. Allow it.")
    print("  Then follow the installer. This script waits until it closes and then")
    print("  looks for FreeCAD.")
    # Not silent: a refused prompt or a virus scanner that blocks it would give no message.
    code = _run_as_administrator(installer)
    if code != 0:
        print(f"  ! The installer stopped with code {code}. It may have been cancelled,\n"
              "    denied administrator rights or blocked by antivirus software.")
    found = find_installed(release) or _search_disk(release)
    if not found:
        raise SystemExit(
            f"[{release.name}] FreeCAD.exe was not found after the installation.\n"
            "If FreeCAD is in another folder, set its path:\n"
            "  setx PYLCSS_FREECAD_EXE \"C:\\path\\to\\FreeCAD.exe\"\n"
            "or add this entry to external_solvers/solver_paths.json:\n"
            "  \"PYLCSS_FREECAD_EXE\": \"C:/path/to/FreeCAD.exe\"")
    print(f"[{release.name}] found: {found[release.env_var]}")
    return found


def _run_as_administrator(installer: Path) -> int:
    """Start the installer and wait for it. Returns its exit code, 1602 if the user refuses.

    ``subprocess`` cannot ask for administrator rights; ``Start-Process -Verb RunAs`` does.
    """
    path = str(installer).replace("'", "''")  # an apostrophe in a PowerShell string
    script = (f"try {{ $p = Start-Process -FilePath '{path}' -Verb RunAs -Wait -PassThru;"
              " if ($null -eq $p) { exit 1602 } else { exit $p.ExitCode } }"
              " catch { Write-Error $_; exit 1602 }")
    run = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script],
        capture_output=True, text=True, encoding="utf-8", errors="replace")
    if run.stderr.strip():
        print(f"  PowerShell: {run.stderr.strip()}")
    return run.returncode


def find_installed(release: Release) -> dict[str, str]:
    """The programs of an installed FreeCAD: from the registry, the default folders or PATH."""
    for folder in (*_registered_folders(), *_default_folders()):
        found = release.executables(folder)
        if found:
            return found
    on_path = shutil.which("FreeCAD")
    return {release.env_var: on_path} if on_path else {}


def _default_folders() -> Iterator[Path]:
    """The folders of the FreeCAD setup, the newest version first. Without administrator rights it
    uses those of the user."""
    for parent in (r"C:\Program Files", r"%LOCALAPPDATA%\Programs", r"%LOCALAPPDATA%"):
        yield from sorted(
            Path(os.path.expandvars(parent)).glob("FreeCAD*"),
            key=lambda folder: [int(number) for number in re.findall(r"\d+", folder.name)], reverse=True)


def _registered_folders() -> Iterator[Path]:
    """The folder that the user chose in the setup. Entries of removed versions often remain."""
    if platform.system() != "Windows":
        return
    for place in _REGISTRY_FOLDERS:
        try:
            run = subprocess.run(["reg", "query", place, "/s", "/f", "FreeCAD"], capture_output=True, text=True,
                                 timeout=10, encoding="utf-8", errors="replace")
        except (OSError, subprocess.SubprocessError):
            continue
        # For example "    InstallLocation    REG_SZ    C:\Program Files\FreeCAD 26.3\"
        for folder in re.findall(r"^\s*InstallLocation\s+REG_SZ\s+(.+?)\s*$", run.stdout, re.MULTILINE):
            if Path(folder).is_dir():
                yield Path(folder)


def _search_disk(release: Release) -> dict[str, str]:
    """Search all folders that programs are installed in."""
    print(f"[{release.name}] not in the usual folders. Searching the disk, which can take 10 seconds...")
    for place in (r"C:\Program Files", r"C:\Program Files (x86)", r"%LOCALAPPDATA%", r"%APPDATA%", r"%PROGRAMDATA%",
                  r"%USERPROFILE%"):
        for program in Path(os.path.expandvars(place)).glob("**/bin/FreeCAD.exe"):
            if "external_solvers" not in program.parts:  # the folder of the download
                return release.executables(program.parent.parent)
    return {}
