# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The projects that were open last, kept in the settings of the user."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from PySide6 import QtCore, QtGui

from pylcss import config

__all__ = [
    "PICTURE_SIZE",
    "forget_project",
    "keep_picture",
    "recent_projects",
    "remember_project",
    "saved_picture",
]

_KEY = "projects/recent"
_KEPT = 8
PICTURE_SIZE = QtCore.QSize(480, 264)


def _settings() -> QtCore.QSettings:
    return QtCore.QSettings("PyLCSS", "PyLCSS")


def recent_projects() -> list[Path]:
    """The last projects, newest first. They can have been moved or deleted since."""
    try:
        stored = json.loads(str(_settings().value(_KEY, "[]")))
    except ValueError:
        return []
    return [Path(path) for path in stored if isinstance(path, str)][:_KEPT]


def _store(paths: list[Path]) -> None:
    for dropped in {*recent_projects()} - {*paths[:_KEPT]}:
        _picture_file(dropped).unlink(missing_ok=True)
    _settings().setValue(_KEY, json.dumps([str(path) for path in paths[:_KEPT]]))


def remember_project(path: str | Path) -> None:
    path = Path(path)
    _store([path, *(known for known in recent_projects() if known != path)])


def forget_project(path: str | Path) -> None:
    _store([known for known in recent_projects() if known != Path(path)])


# -- pictures --------------------------------------------------------------------
def _picture_file(path: Path) -> Path:
    name = hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:24]
    return Path(config.USER_DATA_DIR) / "recent" / f"{name}.png"


def _content(picture: QtGui.QImage) -> QtCore.QRect:
    """The part of *picture* that is not its plain background, with a small margin."""
    import numpy as np

    picture = picture.convertToFormat(QtGui.QImage.Format_RGB32)
    pixels = np.frombuffer(picture.constBits(), np.uint8).reshape(
        picture.height(), picture.bytesPerLine() // 4, 4
    )[:, : picture.width(), :3].astype(int)
    drawn = np.abs(pixels - pixels[0, 0]).max(axis=2) > 12
    if not drawn.any():
        return picture.rect()
    rows, columns = np.flatnonzero(drawn.any(axis=1)), np.flatnonzero(drawn.any(axis=0))
    margin = 12 + max(rows[-1] - rows[0], columns[-1] - columns[0]) // 20
    return QtCore.QRect(
        QtCore.QPoint(int(columns[0] - margin), int(rows[0] - margin)),
        QtCore.QPoint(int(columns[-1] + margin), int(rows[-1] + margin)),
    )


def keep_picture(path: str | Path, picture: QtGui.QImage | None) -> None:
    """Store how a remembered project looked last, as large as its card allows."""
    if picture is None or picture.isNull() or Path(path) not in recent_projects():
        return
    source = _content(picture)
    size = source.size().scaled(PICTURE_SIZE, QtCore.Qt.KeepAspectRatio)
    target = QtCore.QRect(QtCore.QPoint(), size)
    target.moveCenter(QtCore.QRect(QtCore.QPoint(), PICTURE_SIZE).center())
    card = QtGui.QImage(PICTURE_SIZE, QtGui.QImage.Format_RGB32)
    card.fill(picture.pixelColor(0, 0))
    painter = QtGui.QPainter(card)
    painter.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
    # A picture scaled down in one step would show jagged edges.
    painter.drawImage(
        target.topLeft(),
        picture.copy(source.intersected(picture.rect())).scaled(
            size, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation
        ),
    )
    painter.end()
    file = _picture_file(Path(path))
    file.parent.mkdir(parents=True, exist_ok=True)
    if not card.save(str(file), "PNG"):
        raise OSError(f"{file} could not be written")


def saved_picture(path: str | Path) -> QtGui.QPixmap | None:
    """The stored picture, or None when there is none yet."""
    picture = QtGui.QPixmap(str(_picture_file(Path(path))))
    return None if picture.isNull() else picture
