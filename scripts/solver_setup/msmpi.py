# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Microsoft MPI, which lets OpenFOAM use several processor cores on Windows."""

from __future__ import annotations

import os
from pathlib import Path

from .releases import Release
from .windows import run_as_administrator


def is_installed() -> bool:
    system = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    folders = (os.environ.get("MSMPI_BIN", ""), r"C:\Program Files\Microsoft MPI\Bin")
    return (system / "msmpi.dll").is_file() and any(
        (Path(folder) / "mpiexec.exe").is_file() for folder in folders if folder)


def run_installer(release: Release, installer: Path) -> None:
    print(f"[{release.name}] installing. Windows asks for administrator rights.")
    code = run_as_administrator(installer, "-unattend")
    if not is_installed():
        raise SystemExit(f"[{release.name}] was not installed (code {code}). OpenFOAM works without it, on one "
                         "processor core.")
    print(f"[{release.name}] installed.")
