# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Keep surrogate files where blocks, projects, and generated code find them.

Files live in one folder of the user's data. Their names contain a digest of the
content, so training again never replaces a file another project still uses.
Blocks store only the file name, which makes the same project work on another
computer once its files were copied there. Nothing in this module unpickles a
file.
"""

from __future__ import annotations

import os
import re
import shutil
from collections.abc import Iterable
from pathlib import Path, PureWindowsPath
from typing import Any
from uuid import uuid4

from pylcss.mdao.system_modeling.model import resolve_surrogate_path, surrogate_folder
from pylcss.mdao.trust import file_digest, trust_file

PROJECT_FOLDER = "surrogates"
_DIGEST_LENGTH = 16


def save_surrogate(model: Any, label: str) -> str:
    """Write a model that was trained here and return the name for its block."""
    from pylcss.io_manager.data_io import DataExporter

    folder = surrogate_folder()
    folder.mkdir(parents=True, exist_ok=True)
    temporary = folder / f".{uuid4().hex}.tmp"
    try:
        DataExporter.to_pickle(temporary, model)
        name = _file_name(label, temporary)
        os.replace(temporary, folder / name)
    finally:
        temporary.unlink(missing_ok=True)
    trust_file(folder / name)
    return name


def copy_to_project(paths: Iterable[str], project_folder: str | Path) -> list[str]:
    """Copy the files that blocks refer to into a project; returns missing ones."""
    target = Path(project_folder) / PROJECT_FOLDER
    missing = []
    for path in dict.fromkeys(paths):
        try:
            source = resolve_surrogate_path(path)
        except FileNotFoundError:
            missing.append(path)
            continue
        copy = target / source.name
        if source == copy.resolve():
            continue
        target.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, copy)
    return missing


def restore_from_project(path: str, project_folder: str | Path) -> str:
    """Make a project's copy of a surrogate available and return its name.

    The path is returned unchanged when the project carries no such file. The
    file is not trusted here; that is decided before the model is built.
    """
    # Windows rules split paths written on either system.
    name = PureWindowsPath(path).name
    source = Path(project_folder) / PROJECT_FOLDER / name
    if not name or not source.is_file():
        return path
    label = re.sub(rf"_[0-9a-f]{{{_DIGEST_LENGTH}}}$", "", source.stem)
    file_name = _file_name(label, source)
    target = surrogate_folder() / file_name
    if not target.is_file() or file_digest(target) != file_digest(source):
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    return file_name


def _file_name(label: str, path: Path) -> str:
    """Build a readable name that is unique to the content of ``path``."""
    readable = re.sub(r"\W+", "_", label).strip("_") or "surrogate"
    return f"{readable[:60]}_{file_digest(path)[:_DIGEST_LENGTH]}.joblib"


__all__ = [
    "PROJECT_FOLDER",
    "copy_to_project",
    "restore_from_project",
    "save_surrogate",
]
