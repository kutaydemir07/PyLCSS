# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""Start the Windows installer of another program with administrator rights."""

from __future__ import annotations

import subprocess
from pathlib import Path

REFUSED = 1602  # what Windows Installer returns when the user cancels


def run_as_administrator(installer: Path, options: str = "") -> int:
    """Start the installer and wait for it. Returns its exit code, REFUSED if the user refuses.

    ``subprocess`` cannot ask for administrator rights; ``Start-Process -Verb RunAs`` does.
    """
    path = str(installer).replace("'", "''")  # an apostrophe in a PowerShell string
    arguments = f" -ArgumentList '{options}'" if options else ""
    script = (f"try {{ $p = Start-Process -FilePath '{path}'{arguments} -Verb RunAs -Wait -PassThru;"
              f" if ($null -eq $p) {{ exit {REFUSED} }} else {{ exit $p.ExitCode }} }}"
              f" catch {{ Write-Error $_; exit {REFUSED} }}")
    run = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script],
        capture_output=True, text=True, encoding="utf-8", errors="replace")
    if run.stderr.strip():
        print(f"  PowerShell: {run.stderr.strip()}")
    return run.returncode
