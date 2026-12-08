# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Point table for a material curve: a flow curve or a fracture locus.

Rows are (x, y) pairs. The table checks the curve as it is edited, draws a
small preview, and takes points pasted from a spreadsheet (two columns,
separated by tabs, commas, semicolons or spaces).
"""

from __future__ import annotations

import re
from typing import Any, Callable, Sequence

from PySide6 import QtCore, QtGui, QtWidgets

from .forms import NumberEdit

Rows = list[list[float]]


def parse_curve_text(text: str) -> Rows:
    """Rows of two numbers from pasted text; lines without two numbers are skipped.

    A header line ("strain  stress") is skipped too. A decimal comma is read
    as a decimal point when the columns are split by tabs or semicolons.
    """
    rows: Rows = []
    for line in str(text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        if "\t" in line or ";" in line:
            fields = [field.strip().replace(",", ".") for field in re.split(r"[\t;]+", line)]
        else:
            fields = [field for field in re.split(r"[,\s]+", line) if field]
        try:
            numbers = [float(field) for field in fields[:2]]
        except ValueError:
            continue
        if len(numbers) == 2:
            rows.append(numbers)
    return rows


class CurvePreview(QtWidgets.QWidget):
    """A small line plot of the curve points with the axis ranges as labels."""

    def __init__(self, x_label: str, y_label: str, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._rows: Rows = []
        self._x_label = x_label
        self._y_label = y_label
        self.setMinimumHeight(124)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)

    def set_rows(self, rows: Rows) -> None:
        self._rows = [list(row) for row in rows]
        self.update()

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:  # noqa: N802 - Qt API
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        palette = self.palette()
        text_color = palette.color(QtGui.QPalette.WindowText)
        muted = QtGui.QColor(text_color)
        muted.setAlpha(110)
        font = painter.font()
        font.setPointSizeF(max(7.0, font.pointSizeF() - 1.5))
        painter.setFont(font)
        metrics = QtGui.QFontMetrics(font)
        left = metrics.horizontalAdvance("00000.0") + 6
        bottom = metrics.height() + 4
        top = metrics.height() + 4
        area = QtCore.QRectF(left, top, max(10, self.width() - left - 8),
                             max(10, self.height() - bottom - top - 4))
        painter.setPen(muted)
        painter.drawText(QtCore.QRectF(left, 0, area.width(), metrics.height()),
                         QtCore.Qt.AlignLeft, f"{self._y_label} against {self._x_label.lower()}")
        painter.setPen(QtGui.QPen(muted, 1))
        painter.drawRect(area)
        points = [(x, y) for x, y in self._rows]
        if len(points) < 2:
            painter.setPen(text_color)
            painter.drawText(area, QtCore.Qt.AlignCenter, "Two points or more")
            return
        xs = [x for x, _ in points]
        ys = [y for _, y in points]
        x0, x1 = min(xs), max(xs)
        # A far last point (a flow curve carried to a large strain so it is
        # never extrapolated) would squash the rest; show it clipped instead.
        far_end = None
        if len(xs) > 2 and xs[-2] > x0 and xs[-1] - x0 > 4.0 * (xs[-2] - x0):
            far_end = xs[-1]
            x1 = x0 + 1.5 * (xs[-2] - x0)
            ys = ys[:-1] + [ys[-2] + (ys[-1] - ys[-2]) * (x1 - xs[-2]) / (xs[-1] - xs[-2])]
        y0, y1 = min(0.0, min(ys)), max(ys)
        if x1 - x0 <= 0.0:
            x1 = x0 + 1.0
        if y1 - y0 <= 0.0:
            y1 = y0 + 1.0

        def mapped(x: float, y: float) -> QtCore.QPointF:
            return QtCore.QPointF(
                area.left() + (x - x0) / (x1 - x0) * area.width(),
                area.bottom() - (y - y0) / (y1 - y0) * area.height(),
            )

        accent = palette.color(QtGui.QPalette.Highlight)
        painter.save()
        painter.setClipRect(area.adjusted(-3, -3, 3, 3))
        painter.setPen(QtGui.QPen(accent, 2))
        painter.drawPolyline(QtGui.QPolygonF([mapped(x, y) for x, y in points]))
        painter.setBrush(accent)
        for x, y in points:
            painter.drawEllipse(mapped(x, y), 2.5, 2.5)
        painter.restore()
        painter.setPen(text_color)
        painter.drawText(QtCore.QRectF(0, area.top() - 2, left - 4, metrics.height()),
                         QtCore.Qt.AlignRight, f"{y1:.4g}")
        painter.drawText(QtCore.QRectF(0, area.bottom() - metrics.height() + 2, left - 4, metrics.height()),
                         QtCore.Qt.AlignRight, f"{y0:.4g}")
        painter.drawText(QtCore.QRectF(area.left(), area.bottom() + 2, area.width(), metrics.height()),
                         QtCore.Qt.AlignLeft, f"{x0:.4g}")
        right = f"{x1:.4g}" if far_end is None else f"{x1:.4g} … {far_end:.4g}"
        painter.drawText(QtCore.QRectF(area.left(), area.bottom() + 2, area.width(), metrics.height()),
                         QtCore.Qt.AlignRight, right)


class CurveTable(QtWidgets.QWidget):
    """Editable (x, y) points of one curve setting, with checks and a preview.

    ``check(rows)`` returns a message for an invalid curve, or None. A layout
    builds it through the form's editor hook: ``set_value`` shows the setting
    and ``commit(rows)`` stores an edit.
    """

    def __init__(
        self,
        block: Any,
        name: str,
        commit: Callable[[Rows], None],
        *,
        headers: Sequence[str],
        check: Callable[[Rows], str | None] | None = None,
        empty_text: str = "No points yet.",
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._commit = commit
        self._headers = tuple(headers)
        self._check = check
        self._rows: Rows = []
        self._built = False
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self._grid_host = QtWidgets.QWidget()
        self._grid = QtWidgets.QGridLayout(self._grid_host)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setHorizontalSpacing(6)
        self._grid.setVerticalSpacing(3)
        self._grid.setColumnStretch(0, 1)
        self._grid.setColumnStretch(1, 1)
        layout.addWidget(self._grid_host)
        self._empty = QtWidgets.QLabel(empty_text)
        self._empty.setWordWrap(True)
        self._empty.setEnabled(False)
        layout.addWidget(self._empty)
        buttons = QtWidgets.QHBoxLayout()
        buttons.setSpacing(6)
        self._add = QtWidgets.QPushButton("Add Point")
        self._add.setToolTip("Add a point after the last one.")
        self._add.clicked.connect(self._add_row)
        buttons.addWidget(self._add)
        self._paste = QtWidgets.QPushButton("Paste")
        self._paste.setToolTip(
            "Replace the points with two columns copied from a spreadsheet or text file."
        )
        self._paste.clicked.connect(self._paste_rows)
        buttons.addWidget(self._paste)
        buttons.addStretch(1)
        layout.addLayout(buttons)
        self._message = QtWidgets.QLabel("")
        self._message.setWordWrap(True)
        self._message.setStyleSheet("color: #e5534b;")
        self._message.hide()
        layout.addWidget(self._message)
        self._preview = CurvePreview(self._headers[0], self._headers[1])
        layout.addWidget(self._preview)
        self.set_value(block.get_property(name))

    # -- value -------------------------------------------------------------
    def rows(self) -> Rows:
        return [list(row) for row in self._rows]

    def set_value(self, value: Any) -> None:
        rows: Rows = []
        for row in value or []:
            try:
                rows.append([float(row[0]), float(row[1])])
            except (TypeError, ValueError, IndexError):
                continue
        if self._built and rows == self._rows:
            return
        self._rows = rows
        self._rebuild()

    def _changed(self) -> None:
        self._rebuild()
        self._commit(self.rows())

    # -- rows --------------------------------------------------------------
    def _rebuild(self) -> None:
        self._built = True
        while self._grid.count():
            widget = self._grid.takeAt(0).widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        self._grid_host.setVisible(bool(self._rows))
        self._empty.setVisible(not self._rows)
        if self._rows:
            for column, title in enumerate(self._headers):
                header = QtWidgets.QLabel(title)
                header.setEnabled(False)
                self._grid.addWidget(header, 0, column)
        for row, (x, y) in enumerate(self._rows, start=1):
            for column, value in enumerate((x, y)):
                edit = NumberEdit(value)
                edit.committed.connect(
                    lambda number, r=row - 1, c=column: self._set_cell(r, c, float(number))
                )
                self._grid.addWidget(edit, row, column)
            remove = QtWidgets.QToolButton()
            remove.setText("✕")
            remove.setAutoRaise(True)
            remove.setToolTip("Remove this point.")
            remove.clicked.connect(lambda _checked=False, r=row - 1: self._remove(r))
            self._grid.addWidget(remove, row, 2)
        message = self._check(self.rows()) if self._check is not None else None
        self._message.setText(message or "")
        self._message.setVisible(bool(message))
        self._preview.set_rows(self._rows)

    # -- edits -------------------------------------------------------------
    def _set_cell(self, row: int, column: int, value: float) -> None:
        if self._rows[row][column] == value:
            return
        self._rows[row][column] = value
        self._changed()

    def _add_row(self) -> None:
        if not self._rows:
            self._rows.append([0.0, 0.0])
        elif len(self._rows) == 1:
            x, y = self._rows[-1]
            self._rows.append([x + 0.1, y])
        else:
            # Continue the last segment by its own length.
            (x0, y0), (x1, y1) = self._rows[-2], self._rows[-1]
            self._rows.append([x1 + (x1 - x0), y1 + (y1 - y0)])
        self._changed()

    def _remove(self, row: int) -> None:
        del self._rows[row]
        self._changed()

    def _paste_rows(self) -> None:
        rows = parse_curve_text(QtWidgets.QApplication.clipboard().text())
        if len(rows) < 2:
            self._message.setText("The clipboard holds no two-column numbers.")
            self._message.show()
            return
        self._rows = rows
        self._changed()


__all__ = ["CurvePreview", "CurveTable", "parse_curve_text"]
