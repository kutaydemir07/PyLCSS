# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Point table for a material curve: a flow curve or a fracture locus.

Rows are (x, y) pairs, or (x, y1, y2, ...) for several curves over one x
column. The table checks the curve as it is edited, draws a small preview,
and takes points pasted from a spreadsheet (one column per header, separated
by tabs, commas, semicolons or spaces).
"""

from __future__ import annotations

import re
from typing import Any, Callable, Sequence

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.cae.user_interface.number_input import NumberFormatError, parse_decimal, unit_of_label
from pylcss.translation import mid_sentence, tr, tr_message
from pylcss.user_interface.common.language import draw_line
from pylcss.user_interface.common.theme_manager import series_color, set_look

from .entries import NumberEdit

Rows = list[list[float]]


def read_curve_text(text: str, columns: int = 2) -> tuple[Rows, str]:
    """Rows of *columns* numbers from pasted text, and what is wrong with the first bad line.

    Lines that do not start with a number (a header, a remark) are skipped. A decimal comma
    is read when tabs, semicolons or spaces split the columns; a line such as "0,5,250,3"
    can be read in two ways and is a problem.
    """
    rows: Rows = []
    for number, line in enumerate(str(text or "").splitlines(), start=1):
        line = line.strip()
        if not re.match(r"[+\-−.,]?\d", line):
            continue
        spaced = line.split()
        if "\t" in line or ";" in line:
            fields = [field.strip() for field in re.split(r"[\t;]+", line)]
        elif len(spaced) >= columns and not any(field[0] == "," or field[-1] == "," for field in spaced):
            fields = spaced
        else:
            fields = [field for field in re.split(r"[,\s]+", line) if field]
            if len(fields) > columns and "." not in line:
                return rows, (tr("Line {number}, “{line}”: the commas can be decimal commas or separators. "
                              "Write decimal points, or separate the columns with semicolons.",
                                 number=number, line=line))
        try:
            numbers = [parse_decimal(field) for field in fields[:columns]]
        except NumberFormatError as exc:
            return rows, tr("Line {number}: {problem}", number=number, problem=tr_message(exc))
        if len(numbers) != columns:
            return rows, tr("Line {number}, “{line}”: {columns} numbers are needed.",
                            number=number, line=line, columns=columns)
        rows.append(numbers)
    return rows, ""


class CurvePreview(QtWidgets.QWidget):
    """A small line plot of the curve points with the axis ranges as labels.

    With *series* names, each column after the first is a curve of its own.
    """

    def __init__(
        self,
        x_label: str,
        y_label: str,
        parent: QtWidgets.QWidget | None = None,
        *,
        series: Sequence[str] = (),
    ) -> None:
        super().__init__(parent)
        self._rows: Rows = []
        self._model: Callable[[Any], Any] | None = None
        self._x_label = x_label
        self._y_label = y_label
        self._series = tuple(series)
        self.setMinimumHeight(124)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)

    def set_rows(self, rows: Rows) -> None:
        self._rows = [list(row) for row in rows]
        self.update()

    def set_model(self, model: Callable[[Any], Any] | None) -> None:
        """Draw the points as measured ones and *model*, a function of x, as the line."""
        self._model = model
        self.update()

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:  # noqa: N802 - Qt API
        painter = QtGui.QPainter(self)
        painter.setLayoutDirection(QtCore.Qt.LeftToRight)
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
        width = max(10, self.width() - left - 8)
        title = tr("{y} against {x}", y=self._y_label, x=mid_sentence(self._x_label))
        if metrics.horizontalAdvance(title) > width:  # the table above names both columns
            title = metrics.elidedText(self._y_label, QtCore.Qt.ElideRight, int(width))
        # Arabic comes from another font, whose letters are taller than the line of this one.
        top = max(metrics.height(), metrics.boundingRect(title).height()) + 4
        area = QtCore.QRectF(left, top, width, max(10, self.height() - bottom - top - 4))
        painter.setPen(muted)
        draw_line(painter, QtCore.QRectF(left, 0, width, top - 2), title)
        painter.setPen(QtGui.QPen(muted, 1))
        painter.drawRect(area)
        if len(self._rows) < 2:
            return
        xs = [row[0] for row in self._rows]
        curves = [[row[column] for row in self._rows] for column in range(1, len(self._rows[0]))]
        x0, x1 = min(xs), max(xs)
        # A far last point (a flow curve carried to a large strain so it is
        # never extrapolated) would squash the rest; show it clipped instead.
        far_end = None
        if len(xs) > 2 and xs[-2] > x0 and xs[-1] - x0 > 4.0 * (xs[-2] - x0):
            far_end = xs[-1]
            x1 = x0 + 1.5 * (xs[-2] - x0)
            curves = [
                ys[:-1] + [ys[-2] + (ys[-1] - ys[-2]) * (x1 - xs[-2]) / (xs[-1] - xs[-2])]
                for ys in curves
            ]
        line_x = xs
        lines = curves
        if self._model is not None:
            line_x = np.linspace(x0, x1, 80)
            lines = [np.asarray(self._model(line_x), dtype=float).tolist()]
        y0 = min(0.0, min(min(ys) for ys in curves))
        y1 = max(max(ys) for ys in curves)
        if x1 - x0 <= 0.0:
            x1 = x0 + 1.0
        if y1 - y0 <= 0.0:
            y1 = y0 + 1.0

        def mapped(x: float, y: float) -> QtCore.QPointF:
            return QtCore.QPointF(
                area.left() + (x - x0) / (x1 - x0) * area.width(),
                area.bottom() - (y - y0) / (y1 - y0) * area.height(),
            )

        colors = [QtGui.QColor(series_color(index)) for index in range(len(curves))]
        painter.save()
        painter.setClipRect(area.adjusted(-3, -3, 3, 3))
        for index, ys in enumerate(curves):
            color = colors[index]
            painter.setPen(QtGui.QPen(color, 2))
            painter.setBrush(QtCore.Qt.NoBrush)
            painter.drawPolyline(QtGui.QPolygonF([mapped(x, y) for x, y in zip(line_x, lines[index])]))
            painter.setBrush(color)
            for x, y in zip(xs, ys):
                painter.drawEllipse(mapped(x, y), 2.5, 2.5)
        painter.restore()
        if len(curves) > 1 and len(self._series) >= len(curves):
            # A legend of the curve names, colored like their lines.
            x = area.right()
            for index in reversed(range(len(curves))):
                name = self._series[index]
                x -= metrics.horizontalAdvance(name)
                painter.setPen(colors[index])
                painter.drawText(QtCore.QPointF(x, metrics.ascent()), name)
                x -= metrics.horizontalAdvance("  ")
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

    More than two *headers* make rows of one x and several y values; *series*
    then names the curves in the preview's legend. The columns after the first
    show the stored value times *scale*, for a display unit.

    ``check(rows)`` returns a message for an invalid curve, or None, and
    ``start()`` the rows of a new curve instead of one row of zeros. A layout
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
        empty_text: str = "",
        start: Callable[[], Rows] | None = None,
        series: Sequence[str] = (),
        scale: float = 1.0,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._commit = commit
        self._scale = scale
        self._headers = tuple(headers)
        self._columns = max(2, len(self._headers))
        self._check = check
        self._start = start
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
        for column in range(self._columns):
            self._grid.setColumnStretch(column, 1)
        layout.addWidget(self._grid_host)
        self._empty = QtWidgets.QLabel(empty_text)
        self._empty.setWordWrap(True)
        self._empty.setEnabled(False)
        layout.addWidget(self._empty)
        buttons = QtWidgets.QHBoxLayout()
        buttons.setSpacing(6)
        self._add = QtWidgets.QPushButton(tr("Add point"))
        self._add.setToolTip(tr("Adds a point after the last one."))
        self._add.clicked.connect(self._add_row)
        buttons.addWidget(self._add)
        self._paste = QtWidgets.QPushButton(tr("Paste"))
        self._paste.setToolTip(
            tr("Replace the points with {columns} columns copied from a spreadsheet or text file.",
               columns=self._columns)
        )
        self._paste.clicked.connect(self._paste_rows)
        buttons.addWidget(self._paste)
        buttons.addStretch(1)
        layout.addLayout(buttons)
        self._message = QtWidgets.QLabel("")
        self._message.setWordWrap(True)
        set_look(self._message, tone="bad")
        self._message.hide()
        layout.addWidget(self._message)
        self.preview = CurvePreview(
            self._headers[0],
            self._headers[1] if self._columns == 2 else " / ".join(series or self._headers[1:]),
            series=series,
        )
        layout.addWidget(self.preview)
        self.set_value(block.get_property(name) if block is not None else [])

    # -- value -------------------------------------------------------------
    def rows(self) -> Rows:
        return [list(row) for row in self._rows]

    def set_value(self, value: Any) -> None:
        rows: Rows = []
        for row in value or []:
            try:
                x, *values = (float(row[column]) for column in range(self._columns))
            except (TypeError, ValueError, IndexError):
                continue
            rows.append([x, *(value * self._scale for value in values)])
        if self._built and rows == self._rows:
            return
        self._rows = rows
        self._rebuild()

    def show_model(self, model: Callable[[Any], Any] | None) -> None:
        """Draw a function of the first column through the points."""
        self.preview.set_model(model)

    def _changed(self) -> None:
        self._rebuild()
        self._commit([[x, *(value / self._scale for value in values)] for x, *values in self._rows])

    # -- rows --------------------------------------------------------------
    def _rebuild(self) -> None:
        self._built = True
        while self._grid.count():
            widget = self._grid.takeAt(0).widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        self._grid_host.setVisible(bool(self._rows))
        self._empty.setVisible(not self._rows and bool(self._empty.text()))
        if self._rows:
            for column, title in enumerate(self._headers):
                header = QtWidgets.QLabel(title)
                header.setEnabled(False)
                header.setWordWrap(True)
                self._grid.addWidget(header, 0, column, QtCore.Qt.AlignBottom)
        for row, values in enumerate(self._rows, start=1):
            for column, value in enumerate(values):
                edit = NumberEdit(value, unit=unit_of_label(self._headers[column]))
                edit.setProperty("entryNoticeLabel", True)
                edit.notice_changed.connect(self._show_message)
                edit.committed.connect(
                    lambda number, r=row - 1, c=column: self._set_cell(r, c, float(number))
                )
                self._grid.addWidget(edit, row, column)
            remove = QtWidgets.QToolButton()
            remove.setText("✕")
            remove.setAutoRaise(True)
            remove.setToolTip(tr("Remove this point."))
            remove.clicked.connect(lambda _checked=False, r=row - 1: self._remove(r))
            self._grid.addWidget(remove, row, self._columns)
        self._show_message("")
        self.preview.set_rows(self._rows)
        self.preview.setVisible(len(self._rows) > 1)

    def _show_message(self, notice: str) -> None:
        """A notice about the last entry, or else what is wrong with the curve."""
        message = notice or (self._check(self.rows()) if self._check is not None else None)
        self._message.setText(message or "")
        self._message.setVisible(bool(message))

    # -- edits -------------------------------------------------------------
    def _set_cell(self, row: int, column: int, value: float) -> None:
        if self._rows[row][column] == value:
            return
        self._rows[row][column] = value
        self._changed()

    def _add_row(self) -> None:
        if not self._rows:
            self._rows = self._start() if self._start is not None else [[0.0] * self._columns]
        elif len(self._rows) == 1:
            last = self._rows[-1]
            self._rows.append([last[0] + 0.1, *last[1:]])
        else:
            # Continue the last segment by its own length.
            before, last = self._rows[-2], self._rows[-1]
            self._rows.append([b + (b - a) for a, b in zip(before, last)])
        self._changed()

    def _remove(self, row: int) -> None:
        del self._rows[row]
        self._changed()

    def _paste_rows(self) -> None:
        rows, problem = read_curve_text(QtWidgets.QApplication.clipboard().text(), self._columns)
        if problem:
            self._message.setText(tr("The points were not changed.") + f" {problem}")
            self._message.show()
            return
        if len(rows) < 2:
            self._message.setText(tr("The clipboard holds no rows of {columns} numbers.",
                                     columns=self._columns))
            self._message.show()
            return
        self._rows = rows
        self._changed()


__all__ = ["CurvePreview", "CurveTable", "read_curve_text"]
