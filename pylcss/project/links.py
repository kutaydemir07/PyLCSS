# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Which study of the open project a path in an MDAO block means.

Blocks name studies by path, such as ``cad.fea("C:/work/plate.study")``. Saving copies
the study into the project and records what the path stands for. The block then works on
every computer, although its code still shows the first path.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

__all__ = ["find_study", "open_project", "set_open_project"]

_folder: Path | None = None
_links: dict[str, str] = {}


def set_open_project(folder: Path | None, links: Mapping[str, str]) -> None:
    """Resolve study paths in ``folder`` from now on; ``None`` when nothing is saved."""
    global _folder, _links
    _folder, _links = folder, dict(links)


def open_project() -> tuple[Path | None, dict[str, str]]:
    """What ``set_open_project`` was told last, to tell it to another process."""
    return _folder, _links


def find_study(text: str) -> Path | None:
    """Return the project's study for a path in a block, if it has one."""
    if _folder is None:
        return None
    path = _folder / _links.get(text, text)
    return path if path.is_file() else None
