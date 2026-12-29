# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The column of a table that names variables: the name, then the label of its block."""

from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.user_interface.common.theme_manager import COLORS

__all__ = ["LabelDelegate", "name_item", "says_more"]

_LABEL = QtCore.Qt.UserRole + 20
_GAP = 10
_MOST_ROOM = 190  # that a label asks for


def says_more(label: str, name: str) -> bool:
    """Whether the label is more than the name in other letters, such as "Mass" for mass."""
    return bool(label) and label.casefold() != name.replace("_", " ").casefold()


def name_item(name: str, label: str = "") -> QtWidgets.QTableWidgetItem:
    """The cell of a variable. Its text is the name alone, so it copies and sorts as such."""
    item = QtWidgets.QTableWidgetItem(name)
    if says_more(label, name):
        item.setData(_LABEL, label)
        item.setToolTip(f"{name}\n{label}")
    return item


class LabelDelegate(QtWidgets.QStyledItemDelegate):
    """Writes the label in a softer color after the name, as far as there is room."""

    def paint(self, painter, option, index) -> None:
        super().paint(painter, option, index)
        label = index.data(_LABEL)
        if not label:
            return
        cell = QtWidgets.QStyleOptionViewItem(option)
        self.initStyleOption(cell, index)
        style = cell.widget.style() if cell.widget is not None else QtWidgets.QApplication.style()
        area = style.subElementRect(QtWidgets.QStyle.SE_ItemViewItemText, cell, cell.widget)
        margin = style.pixelMetric(QtWidgets.QStyle.PM_FocusFrameHMargin, cell, cell.widget) + 1
        used = margin + cell.fontMetrics.horizontalAdvance(cell.text) + _GAP
        if option.direction == QtCore.Qt.RightToLeft:
            area.adjust(margin, 0, -used, 0)
        else:
            area.adjust(used, 0, -margin, 0)
        if area.width() < 2 * _GAP:
            return
        painter.save()
        painter.setFont(cell.font)
        painter.setPen(QtGui.QColor(COLORS["text_soft"]))
        shown = cell.fontMetrics.elidedText(label, QtCore.Qt.ElideRight, area.width())
        painter.drawText(area, QtCore.Qt.AlignLeading | QtCore.Qt.AlignVCenter | QtCore.Qt.TextSingleLine, shown)
        painter.restore()

    def sizeHint(self, option, index) -> QtCore.QSize:  # noqa: N802 - Qt API
        size = super().sizeHint(option, index)
        if label := index.data(_LABEL):
            size.setWidth(size.width() + _GAP + min(option.fontMetrics.horizontalAdvance(label), _MOST_ROOM))
        return size
