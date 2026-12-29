# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Find the files that studies and MDAO blocks refer to."""

from __future__ import annotations

import ast
import hashlib
from collections.abc import Callable, Iterator
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any

__all__ = ["content_digest", "file_references", "study_paths_in", "unique_name"]

# Geometry sources that read a file; the others may keep the path of an earlier choice.
_FILE_SOURCES = {"CAD File", "Mesh File", "FEA Mesh File", "Shell Mesh (NPZ)", "FreeCAD Part"}

#: Settings of a lattice infill that name a file.
_LATTICE_FILES = ("infill_grading_field_path", "infill_cell_size_field_path", "infill_mesh_lattice_file")


def file_references(study: dict[str, Any]) -> Iterator[tuple[dict[str, Any], str]]:
    """Yield the settings and the key of every file the saved form of a study reads."""
    for part in study.get("parts") or []:
        geometry = part.get("geometry") or {}
        if geometry.get("source") in _FILE_SOURCES and geometry.get("filepath"):
            yield geometry, "filepath"
    if study.get("kind") == "lattice":
        settings = study.get("solver") or {}
        for key in _LATTICE_FILES:
            if settings.get(key):
                yield settings, key


def study_paths_in(data: Any) -> Iterator[str]:
    """Yield every study path written as text in the Python code inside ``data``."""
    if isinstance(data, dict):
        data = list(data.values())
    if isinstance(data, list):
        for item in data:
            yield from study_paths_in(item)
    elif isinstance(data, str) and ".study" in data:
        try:
            tree = ast.parse(data)
        except (SyntaxError, ValueError):
            return  # a note, or code that cannot run either
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if node.value.lower().endswith(".study") and "\n" not in node.value:
                    yield node.value


def unique_name(name: str, is_taken: Callable[[str], bool]) -> str:
    """Number ``name`` until it is free."""
    path = PurePosixPath(name)
    number = 2
    while is_taken(name):
        name = f"{path.parent}/{path.stem} {number}{path.suffix}"
        number += 1
    return name


def content_digest(path: Path) -> str:
    """The SHA-256 of a file, computed again only after the file changed."""
    stat = path.stat()
    return _digest(str(path), stat.st_size, stat.st_mtime_ns)


@lru_cache(maxsize=256)
def _digest(path: str, _size: int, _modified: int) -> str:
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()
