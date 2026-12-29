# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Copy or save a chart as a picture."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

from PySide6 import QtGui, QtWidgets

from pylcss.translation import tr
from pylcss.user_interface.common.file_saving import save_file, with_ending

__all__ = ["chart_picture", "picture_actions"]

_SCALE = 3  # sharp enough for a document


def chart_picture(card: QtWidgets.QWidget) -> QtGui.QPixmap:
    """The card as it is on the screen, without its buttons and list boxes."""
    controls = [
        *card.findChildren(QtWidgets.QAbstractButton), *card.findChildren(QtWidgets.QComboBox)
    ]
    shown = [control for control in controls if not control.isHidden()]
    for control in shown:
        control.hide()
    pixmap = QtGui.QPixmap(card.size() * _SCALE)
    pixmap.setDevicePixelRatio(_SCALE)
    card.render(pixmap)
    for control in shown:
        control.show()
    return pixmap


def write_picture(picture: QtGui.QPixmap, path: Path) -> None:
    """Save a picture; Qt only answers False if that fails."""
    if not picture.save(str(path)):
        raise OSError(str(path))


def picture_actions(card: QtWidgets.QWidget, title: Callable[[], str]) -> list[QtGui.QAction]:
    """Menu entries that copy and save the picture of a card. ``title`` names the file."""

    def save() -> None:
        name = re.sub(r'[<>:"/\\|?*\n]+', " ", title()).strip()  # Windows refuses these in a file name
        path, _filter = QtWidgets.QFileDialog.getSaveFileName(
            card, tr("Save the chart"), f"{name}.png", tr("Pictures (*.png)")
        )
        if not path:
            return
        save_file(card, with_ending(path, ".png"), lambda path: write_picture(chart_picture(card), path))

    copy_action = QtGui.QAction(tr("Copy the chart"), card)
    copy_action.triggered.connect(
        lambda: QtWidgets.QApplication.clipboard().setPixmap(chart_picture(card))
    )
    save_action = QtGui.QAction(tr("Save the chart\u2026"), card)
    save_action.triggered.connect(save)
    return [copy_action, save_action]
