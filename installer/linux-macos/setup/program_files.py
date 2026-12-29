# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The files of PyLCSS in the installation folder."""

from __future__ import annotations

import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import time

from common import LINUX, SetupError

# Folders of ``app`` that belong to one version. Solvers and parts of FreeCAD are beside them.
_REPLACED = ("pylcss", "data", "scripts")


def version(app: Path) -> str:
    project = (app / "pyproject.toml").read_text(encoding="utf-8")
    return re.search(r'^version\s*=\s*"([^"]+)"', project, re.MULTILINE).group(1)


def _receipt_file(root: Path) -> Path:
    return root / "install" / "installation.json"


def receipt(root: Path) -> dict:
    try:
        value = json.loads(_receipt_file(root).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def write_receipt(root: Path, python: Path, version: str, workspaces: tuple[str, ...]) -> None:
    """Written last: an example that is newer than this file was saved by the user."""
    found = subprocess.run([str(python), "--version"], capture_output=True, text=True, check=True)
    _receipt_file(root).write_text(json.dumps({
        "product": "PyLCSS",
        "workspaces": list(workspaces),
        "version": version,
        "installed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": found.stdout.strip(),
    }, indent=2) + "\n", encoding="utf-8")


# -- checks ----------------------------------------------------------------------
def check_folder(root: Path) -> None:
    """Setup replaces folders such as ``app`` and ``runtime``, so they must be its own."""
    if root.is_dir() and any(root.iterdir()) and not (root / "install").is_dir():
        raise SetupError(f"{root} already contains other files. Choose an empty or a new folder with --folder.")
    if (root / "app" / ".git").exists() or root == Path.home():
        raise SetupError(f"{root} cannot be used. Choose an empty or a new folder with --folder.")


def check_not_running(root: Path) -> None:
    if not (root / "runtime").exists():
        return
    found = subprocess.run(["ps", "-axo", "args="], capture_output=True, text=True, errors="replace", check=False)
    if f"{root}/runtime/python/bin/" in found.stdout:
        raise SetupError("PyLCSS is running. Save your work, close it and run setup again.")


# -- examples --------------------------------------------------------------------
def documents() -> Path:
    if LINUX and shutil.which("xdg-user-dir"):
        found = subprocess.run(["xdg-user-dir", "DOCUMENTS"], capture_output=True, text=True, check=False)
        folder = Path(found.stdout.strip())
        if folder.is_absolute() and folder != Path.home():
            return folder
    return Path.home() / "Documents"


def keep_edited_examples(root: Path) -> Path | None:
    """Copy the examples that the user saved over to the documents, before they are replaced."""
    examples = root / "app" / "data"
    if not examples.is_dir() or not _receipt_file(root).is_file():
        return None
    installed = _receipt_file(root).stat().st_mtime
    edited = [path for path in examples.rglob("*") if path.is_file() and path.stat().st_mtime > installed]
    target = documents() / "PyLCSS" / time.strftime("Edited examples %Y-%m-%d %H%M%S")
    for path in edited:
        copy = target / path.relative_to(examples)
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, copy)
    return target if edited else None


# -- copying ---------------------------------------------------------------------
def copy(payload: Path, root: Path) -> None:
    """Replace PyLCSS, and Python if this setup brings another one.

    The packages stay in a Python that is already there, so a repeated setup
    only downloads what is missing.
    """
    app, python = root / "app", root / "runtime" / "python"
    for name in _REPLACED:
        shutil.rmtree(app / name, ignore_errors=True)
    shutil.copytree(payload / "app", app, dirs_exist_ok=True)
    build = (payload / "python" / "BUILD").read_text(encoding="utf-8")
    try:
        same = (python / "BUILD").read_text(encoding="utf-8") == build
    except OSError:
        same = False
    if not same:
        shutil.rmtree(python, ignore_errors=True)
        shutil.copytree(payload / "python", python, symlinks=True, ignore=shutil.ignore_patterns("BUILD"))
        # Python finds PyLCSS from every folder. The path is relative, so that it can hold any letters.
        packages = next((python / "lib").glob("python3.*")) / "site-packages"
        (packages / "pylcss.pth").write_text("../../../../../app\n", encoding="utf-8")
        (python / "BUILD").write_text(build, encoding="utf-8")


def quoted(path: Path) -> str:
    return shlex.quote(str(path))


def write_uninstaller(root: Path, payload: Path) -> None:
    """With the names of the files that it may delete, because the user can save others beside them."""
    names = sorted(path.name for path in (payload / "app").iterdir() if path.is_file())
    (root / "install" / "app-files.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    shutil.copyfile(payload / "setup" / "uninstall.sh", root / "uninstall.sh")
