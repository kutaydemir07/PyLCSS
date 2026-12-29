# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The folders of the solvers, and the file from which PyLCSS reads their executables."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def install_root() -> Path:
    return REPO_ROOT / "external_solvers"


def config_file() -> Path:
    """PyLCSS reads this file when it starts, in ``pylcss.cae.solver_backends.execution``."""
    return install_root() / "solver_paths.json"


def write_paths(executables: dict[str, str]) -> None:
    """Add the executables, by environment variable, to those that are already known."""
    known: dict[str, str] = {}
    if config_file().exists():
        try:
            stored = json.loads(config_file().read_text(encoding="utf-8"))
            known = stored if isinstance(stored, dict) else {}
        except (OSError, ValueError):
            pass
    known.update({name: _portable(path) for name, path in executables.items()})
    install_root().mkdir(parents=True, exist_ok=True)
    config_file().write_text(json.dumps(known, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {config_file()}")
    print("  PyLCSS reads these paths when it starts.")

    lines = ["# Written by scripts/install_solvers.py"]
    for name, path in known.items():
        lines += [f"export {name}={path}", "set {}={}".format(name, path.replace("/", "\\"))]
    variables = install_root() / "env.txt"
    variables.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {variables}  (only needed to run the solvers outside PyLCSS)")


def _portable(path: str) -> str:
    """A path in the program folder without that folder, so that the folder can be moved."""
    resolved = Path(path).resolve()
    root = REPO_ROOT.resolve()
    return resolved.relative_to(root).as_posix() if resolved.is_relative_to(root) else path
