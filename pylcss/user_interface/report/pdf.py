# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE.
"""Put a report on A4 pages.

A report becomes a list of pieces, such as a heading, a row of figures or a table.
Each piece knows its height, so the pages are filled before anything is drawn: a
heading stays with what follows it, a table goes on below its repeated head, and
no line of text is cut at the end of a page.
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Iterable, Iterator, Sequence
from html import unescape
from pathlib import Path

from PySide6 import QtCore, QtGui

from pylcss import __version__
from pylcss.translation import tr
from pylcss.translation.shaping import has_arabic
from pylcss.user_interface.common.language import interface_fonts
from pylcss.user_interface.common.theme_manager import FONT_FAMILIES

from .content import Card, ColorScale, Facts, Figure, Html, Legend, Painting, Report, Table

__all__ = ["write_report"]

_PT = 10.0  # units of the page in one point
_MARGIN_MM = 15.0
_HEADER = 26 * _PT  # from the second page on
_FOOTER = 24 * _PT
_GAP = 14 * _PT  # between the columns of cards, figures and facts

_INK = "#15181b"
_SOFT = "#5f686f"
_RULE = "#dcdfe2"
_PANEL = "#f4f5f6"
_BRAND = "#17365d"
_WARNING, _WARNING_PANEL = "#c77d0a", "#fdf6e9"
_ARROW = "#d13438"
_SWATCH = 7.5 * _PT  # height of the color of the values above or below a scale

_NORMAL, _BOLD = QtGui.QFont.Weight.Normal, QtGui.QFont.Weight.DemiBold
_START, _END = QtCore.Qt.AlignmentFlag.AlignLeft, QtCore.Qt.AlignmentFlag.AlignRight
_CENTER = QtCore.Qt.AlignmentFlag.AlignHCenter

_LOGO = Path(__file__).resolve().parents[1] / "icon.png"


class _Text:
    """A text broken into lines of one width."""

    def __init__(self, text: str, size: float, width: float, *, bold: bool = False,
                 color: str = _INK, align: QtCore.Qt.AlignmentFlag = _START) -> None:
        plain, subscripts = _subscripts(text) if isinstance(text, Html) else (str(text), [])
        font = QtGui.QFont()
        font.setFamilies([*FONT_FAMILIES, *interface_fonts()])
        font.setPixelSize(round(size * _PT))
        font.setWeight(_BOLD if bold else _NORMAL)
        font.setHintingPreference(QtGui.QFont.HintingPreference.PreferNoHinting)
        # A language from right to left begins at the other side, but keeps "-0.5 mm" in one piece.
        direction = QtGui.QGuiApplication.layoutDirection()
        if direction == QtCore.Qt.LayoutDirection.RightToLeft:
            align = {_START: _END, _END: _START}.get(align, align)
            if not has_arabic(plain):
                direction = QtCore.Qt.LayoutDirection.LeftToRight
        option = QtGui.QTextOption(align | QtCore.Qt.AlignmentFlag.AlignAbsolute)
        option.setTextDirection(direction)
        option.setWrapMode(QtGui.QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        self._layout = QtGui.QTextLayout(plain.replace("\n", "\u2028"), font)
        self._layout.setTextOption(option)
        self._layout.setFormats([_lowered(start, length) for start, length in subscripts])
        self.color = color
        self.width = width
        self.height = 0.0
        self._layout.beginLayout()
        while (line := self._layout.createLine()).isValid():
            line.setLineWidth(width)
            line.setPosition(QtCore.QPointF(0.0, self.height))
            self.height += line.height()
        self._layout.endLayout()
        self.ascent = self._layout.lineAt(0).ascent() if self._layout.lineCount() else 0.0

    def used_width(self) -> float:
        """Width of the longest line."""
        lines = range(self._layout.lineCount())
        return max((self._layout.lineAt(index).naturalTextWidth() for index in lines), default=0.0)

    def draw(self, painter: QtGui.QPainter, x: float, y: float) -> None:
        painter.setPen(QtGui.QColor(self.color))
        self._layout.draw(painter, QtCore.QPointF(x, y))


def _subscripts(text: str) -> tuple[str, list[tuple[int, int]]]:
    """The plain text, and where its subscripts start and how long they are."""
    plain, places = "", []
    for index, part in enumerate(re.split(r"</?sub>", text)):
        part = unescape(re.sub(r"<[^>]*>", "", part))
        if index % 2 and part:
            places.append((len(plain), len(part)))
        plain += part
    return plain, places


def _lowered(start: int, length: int) -> QtGui.QTextLayout.FormatRange:
    lowered = QtGui.QTextLayout.FormatRange()
    lowered.start, lowered.length = start, length
    lowered.format.setVerticalAlignment(QtGui.QTextCharFormat.VerticalAlignment.AlignSubScript)
    return lowered


def _natural_width(text: str, size: float, *, bold: bool = False) -> float:
    return _Text(text, size, 1e6, bold=bold).used_width()


class _Canvas:
    """Draws on the page; for a language written from right to left it swaps the sides."""

    def __init__(self, painter: QtGui.QPainter, width: float) -> None:
        self.painter = painter
        self.width = width
        self._mirrored = QtGui.QGuiApplication.isRightToLeft()

    def _place(self, x: float, y: float, width: float, height: float) -> QtCore.QRectF:
        return QtCore.QRectF(self.width - x - width if self._mirrored else x, y, width, height)

    def text(self, text: _Text, x: float, y: float) -> None:
        text.draw(self.painter, self._place(x, y, text.width, text.height).x(), y)

    def panel(self, x: float, y: float, width: float, height: float, color: str, radius: float = 0.0) -> None:
        self.painter.setPen(QtCore.Qt.PenStyle.NoPen)
        self.painter.setBrush(QtGui.QColor(color))
        self.painter.drawRoundedRect(self._place(x, y, width, height), radius, radius)

    def arrow(self, x: float, y: float, size: float, color: str) -> None:
        """An arrow whose tip is at a place and points away from the side where the text begins."""
        place = self._place(x - size, y - 0.6 * size, size, 1.2 * size)
        tip, back = (place.left(), place.right()) if self._mirrored else (place.right(), place.left())
        self.painter.setPen(QtCore.Qt.PenStyle.NoPen)
        self.painter.setBrush(QtGui.QColor(color))
        self.painter.drawPolygon(QtGui.QPolygonF([
            QtCore.QPointF(tip, y), QtCore.QPointF(back, place.top()), QtCore.QPointF(back, place.bottom())]))

    def rule(self, x: float, y: float, width: float, color: str = _RULE, thickness: float = 0.6) -> None:
        self.panel(x, y, width, thickness * _PT, color)

    def image(self, image: QtGui.QImage, x: float, y: float, width: float, height: float) -> None:
        self.painter.drawImage(self._place(x, y, width, height), image)

    def paint(self, painting: Painting, x: float, y: float, width: float, height: float) -> None:
        place = self._place(x, y, width, height)
        self.painter.save()
        self.painter.setClipRect(place)
        painting(self.painter, place)
        self.painter.restore()


# ---- Pieces of a page ----


class _Piece:
    space = 0.0  # above it, unless it starts a page
    keep = False  # on one page with the piece after it
    height = 0.0

    @property
    def least(self) -> float:
        """The room without which it does not start on a page."""
        return self.height

    def fit(self, room: float, page: float) -> tuple[_Piece | None, _Piece | None]:
        """What goes into *room*, and what is left for the next page of height *page*."""
        return (self, None) if self.height <= room else (None, self)

    def draw(self, canvas: _Canvas, y: float) -> None:
        raise NotImplementedError


class _Title(_Piece):
    """Logo, kind, name and facts at the top of the first page."""

    def __init__(self, report: Report, width: float) -> None:
        self._logo = QtGui.QImage(str(_LOGO))
        self._size = 34 * _PT
        self._x = self._size + 11 * _PT
        self._kind = _Text(report.kind, 9, width - self._x, color=_SOFT)
        self._name = _Text(report.title, 18, width - self._x, bold=True, color=_BRAND)
        self._facts_y = max(self._kind.height + self._name.height, self._size) + 12 * _PT
        rows = list(report.facts)
        column = (width - _GAP * (len(rows) - 1)) / max(len(rows), 1)
        self._facts = [
            (index * (column + _GAP), _Text(name, 7.5, column, color=_SOFT), _Text(value, 9, column))
            for index, (name, value) in enumerate(rows)
        ]
        facts = max((name.height + value.height for _x, name, value in self._facts), default=0.0)
        self.height = self._facts_y + facts + 10 * _PT
        self._width = width

    def draw(self, canvas: _Canvas, y: float) -> None:
        canvas.image(self._logo, 0, y, self._size * self._logo.width() / max(self._logo.height(), 1), self._size)
        canvas.text(self._kind, self._x, y)
        canvas.text(self._name, self._x, y + self._kind.height)
        for x, name, value in self._facts:
            canvas.text(name, x, y + self._facts_y)
            canvas.text(value, x, y + self._facts_y + name.height)
        canvas.rule(0, y + self.height, self._width, _BRAND, 1.2)


class _Cards(_Piece):
    space = 14 * _PT

    def __init__(self, cards: Sequence[Card], width: float) -> None:
        gap, self._pad = 8 * _PT, 9 * _PT
        self._card = (width - gap * (len(cards) - 1)) / len(cards)
        inner = self._card - 2 * self._pad
        self._columns = [
            (index * (self._card + gap), [
                _Text(card.label, 8, inner, color=_SOFT),
                self._value(card.value, inner),
                _Text(card.note, 7.5, inner, color=_SOFT) if card.note else None,
            ])
            for index, card in enumerate(cards)
        ]
        self._label = max(texts[0].height for _x, texts in self._columns)
        self._number = max(texts[1].height for _x, texts in self._columns)
        note = max((texts[2].height for _x, texts in self._columns if texts[2]), default=0.0)
        self.height = 2 * self._pad + self._label + self._number + note + 3 * _PT

    @staticmethod
    def _value(text: str, width: float) -> _Text:
        """The value on one line, as large as it can be."""
        sizes = (15, 13, 11)
        size = next((size for size in sizes if _natural_width(text, size, bold=True) <= width), sizes[-1])
        return _Text(text, size, width, bold=True)

    def draw(self, canvas: _Canvas, y: float) -> None:
        for x, (label, value, note) in self._columns:
            canvas.panel(x, y, self._card, self.height, _PANEL, 4 * _PT)
            x, top = x + self._pad, y + self._pad
            canvas.text(label, x, top)
            top += self._label + 1 * _PT
            canvas.text(value, x, top + self._number - value.height)
            if note:
                canvas.text(note, x, top + self._number + 2 * _PT)


class _Warning(_Piece):
    """One warning; those of a report touch each other and look like one box."""

    def __init__(self, text: str, width: float, *, title: str = "", last: bool = False) -> None:
        self._pad = 10 * _PT
        inner = width - 2 * self._pad
        self._title = _Text(title, 8.5, inner, bold=True, color=_WARNING) if title else None
        self._text = _Text(text, 8.5, inner)
        self._above = 8 * _PT if title else 4 * _PT
        if title:
            self.space = 10 * _PT
        head = self._title.height + 2 * _PT if self._title else 0.0
        self.height = self._above + head + self._text.height + (8 * _PT if last else 0.0)
        self._width = width

    def draw(self, canvas: _Canvas, y: float) -> None:
        canvas.panel(0, y, self._width, self.height, _WARNING_PANEL)
        canvas.panel(0, y, 2.5 * _PT, self.height, _WARNING)
        y += self._above
        if self._title:
            canvas.text(self._title, self._pad, y)
            y += self._title.height + 2 * _PT
        canvas.text(self._text, self._pad, y)


class _Heading(_Piece):
    space = 20 * _PT
    keep = True

    def __init__(self, text: str, width: float) -> None:
        self._text = _Text(text, 13, width, bold=True, color=_BRAND)
        self.height = self._text.height + 5 * _PT

    def draw(self, canvas: _Canvas, y: float) -> None:
        canvas.text(self._text, 0, y)


class _Scale:
    """The color legend beside a picture."""

    def __init__(self, scale: ColorScale, *, widest: float) -> None:
        self._bar = 7 * _PT
        self._scale = scale
        self._left = 5 * _PT if scale.mark is not None else 0.0  # room for the arrow
        outside = [text for color, text in ((scale.above, scale.above_label), (scale.below, scale.below_label)) if color]
        labels = [_Text(label, 7, widest) for label in scale.labels]
        self._label = 1 * _PT + max(
            (label.used_width() for label in [*labels, *(_Text(text, 7, widest) for text in outside)]), default=0.0)
        self._labels = [_Text(label, 7, self._label) for label in scale.labels]
        self._title = _Text(scale.title, 7, widest, bold=True)
        self._note = _Text(scale.note, 7, widest) if scale.note else None
        line = labels[0].height if labels else 0.0
        # The value beside a color outside the scale keeps clear of the last value of the scale.
        self._swatch = line + 0.5 * _SWATCH if scale.above else 0.0
        self._tail = line + 0.5 * _SWATCH if scale.below else 0.0
        self._foot = self._tail + (self._note.height + 3 * _PT if self._note else 0.0)
        self.least = self._title.height + 4 * _PT + self._swatch + 1.15 * len(labels) * line + self._foot
        self.width = self._left + max(
            self._bar + 4 * _PT + self._label, self._title.used_width() + 1 * _PT,
            self._note.used_width() + 1 * _PT if self._note else 0.0)

    def draw(self, canvas: _Canvas, x: float, y: float, height: float) -> None:
        x += self._left
        canvas.text(self._title, x, y)
        line = self._labels[0].height if self._labels else 0.0
        top = y + self._title.height + 4 * _PT + self._swatch + line / 2
        length = min(y + height - self._foot - line / 2 - top, 130 * _PT)
        for color, text, place in (
            (self._scale.above, self._scale.above_label, top - self._swatch),
            (self._scale.below, self._scale.below_label, top + length + self._tail - _SWATCH),
        ):
            if color:
                canvas.panel(x, place, self._bar, _SWATCH, color)
                canvas.text(_Text(text, 7, self._label), x + self._bar + 4 * _PT, place + 0.5 * (_SWATCH - line))
        count = len(self._scale.colors)
        for index, color in enumerate(reversed(self._scale.colors)):
            # The bands overlap a little, so that no light line shows between them.
            band = length / count
            canvas.panel(x, top + index * band, self._bar, min(1.5 * band, length - index * band), color)
        steps = max(len(self._labels) - 1, 1)
        for index, label in enumerate(reversed(self._labels)):
            canvas.text(label, x + self._bar + 4 * _PT, top + index * length / steps - line / 2)
        if self._note:
            below = top + length + self._tail + line / 2 + 3 * _PT
            canvas.text(self._note, x, below)
            if self._scale.mark is not None:
                for middle in (top + (1.0 - self._scale.mark) * length, below + line / 2):
                    canvas.arrow(x - 1 * _PT, middle, 4 * _PT, _ARROW)


class _Figures(_Piece):
    """One figure over the whole width, or two side by side."""

    space = 8 * _PT

    def __init__(self, figures: Sequence[Figure], width: float, *, picture_height: float = 0.0) -> None:
        self._figures, self._width = figures, width
        self._cell = (width - _GAP * (len(figures) - 1)) / len(figures)
        highest = (255 if len(figures) == 1 else 190) * _PT
        self._images = [QtGui.QImage.fromData(figure.png_bytes) for figure in figures]
        self._titles = [_Text(figure.title, 9, self._cell, bold=True) for figure in figures]
        self._captions = [_Text(figure.caption, 7.5, self._cell, color=_SOFT) for figure in figures]
        self._scales = [
            _Scale(figure.scale, widest=self._cell * 0.32) if figure.scale else None for figure in figures
        ]
        self._places = [
            self._cell - (scale.width + 8 * _PT if scale else 0.0) for scale in self._scales
        ]
        self._shapes = [
            figure.aspect if figure.paint else image.width() / max(image.height(), 1)
            for figure, image in zip(figures, self._images)
        ]
        legends = max((scale.least for scale in self._scales if scale), default=0.0)
        self._picture = max(legends, picture_height or min(
            max(place / shape for place, shape in zip(self._places, self._shapes)), highest
        ))
        self._title = max(text.height for text in self._titles) + 4 * _PT
        captions = [text.height for figure, text in zip(figures, self._captions) if figure.caption]
        self._rest = self._title + (max(captions) + 4 * _PT if captions else 0.0)
        self.height = self._rest + self._picture

    @property
    def least(self) -> float:
        # The text of a painted plot does not get smaller with it.
        share = 1.0 if any(figure.paint for figure in self._figures) else 0.72
        return self._rest + max([share * self._picture, *(scale.least for scale in self._scales if scale)])

    def fit(self, room: float, page: float) -> tuple[_Piece | None, _Piece | None]:
        if self.height <= room:
            return self, None
        if self.least <= room:
            return _Figures(self._figures, self._width, picture_height=room - self._rest), None
        return None, self

    def draw(self, canvas: _Canvas, y: float) -> None:
        for index, figure in enumerate(self._figures):
            left = index * (self._cell + _GAP)
            canvas.text(self._titles[index], left, y)
            top, place, shape = y + self._title, self._places[index], self._shapes[index]
            width = min(place, self._picture * shape)
            height = width / shape
            x = left + (place - width) / 2
            if figure.paint:
                canvas.paint(figure.paint, x, top, width, height)
            else:
                canvas.image(self._images[index], x, top + (self._picture - height) / 2, width, height)
            if (scale := self._scales[index]) is not None:
                scale.draw(canvas, left + self._cell - scale.width, top, self._picture)
            canvas.text(self._captions[index], left, top + self._picture + 4 * _PT)


class _Legend(_Piece):
    space = 6 * _PT
    keep = True

    def __init__(self, legend: Legend, width: float) -> None:
        self._symbol = 9 * _PT
        self._entries = []
        x = y = 0.0
        for label, painting in legend.items:
            text = _Text(label, 8, min(_natural_width(label, 8) + 1 * _PT, width - self._symbol - 5 * _PT))
            entry = self._symbol + 5 * _PT + text.width
            if x and x + entry > width:
                x, y = 0.0, self.height + 3 * _PT
            self._entries.append((x, y, text, painting))
            self.height = max(self.height, y + text.height)
            x += entry + 16 * _PT

    def draw(self, canvas: _Canvas, y: float) -> None:
        for x, row, text, painting in self._entries:
            line = min(text.height, 12 * _PT)
            canvas.paint(painting, x, y + row + (line - self._symbol) / 2, self._symbol, self._symbol)
            canvas.text(text, x + self._symbol + 5 * _PT, y + row)


class _Rows(_Piece):
    """A title and rows of cells; what does not fit goes on on the next page."""

    space = 12 * _PT
    size = 8.0
    pad = 3 * _PT  # above and below the text of a row
    whole = 6  # rows of a table that is never divided

    def __init__(self, title: str, columns: Sequence[tuple[float, float]], width: float,
                 rows: list[list[_Text]], *, head: list[_Text] | None = None, note: str = "",
                 goes_on: bool = False) -> None:
        self._name, self._columns, self._width = title, columns, width
        self._rows, self._head, self._note_text, self._goes_on = rows, head, note, goes_on
        if not title:
            self.space = 3 * _PT  # its heading stands right above it
        shown = tr("{title} (continued)", title=title) if goes_on and title else title
        self._title = _Text(shown, 9.5, width, bold=True) if title else None
        self._note = _Text(note, 7.5, width, color=_SOFT) if note else None
        self._top = (self._title.height + 4 * _PT if self._title else 0.0) + (
            self._row_height(head) if head else 0.0)
        self._heights = [self._row_height(row) for row in rows]
        self._end = self._note.height + 4 * _PT if self._note else 0.0
        self.height = self._top + sum(self._heights) + self._end

    def _row_height(self, row: list[_Text]) -> float:
        first = max(text.ascent for text in row)
        return max(first - text.ascent + text.height for text in row) + 2 * self.pad

    @property
    def least(self) -> float:
        return self.height if len(self._rows) <= self.whole else self._top + sum(self._heights[:3])

    def fit(self, room: float, page: float) -> tuple[_Piece | None, _Piece | None]:
        if self.height <= room:
            return self, None
        # A short table goes to the next page as a whole, a long one is divided.
        if len(self._rows) <= self.whole:
            return None, self
        count, used = 0, self._top
        while count < len(self._rows) and used + self._heights[count] <= room:
            used += self._heights[count]
            count += 1
        count = min(count, len(self._rows) - 2)  # no single row on the next page
        if count < 3:
            return None, self
        return (
            self._part(self._rows[:count], note="", goes_on=self._goes_on),
            self._part(self._rows[count:], note=self._note_text, goes_on=True),
        )

    def _part(self, rows: list[list[_Text]], *, note: str, goes_on: bool) -> _Rows:
        return _Rows(self._name, self._columns, self._width, rows, head=self._head, note=note, goes_on=goes_on)

    def draw(self, canvas: _Canvas, y: float) -> None:
        if self._title:
            canvas.text(self._title, 0, y)
            y += self._title.height + 4 * _PT
        if self._head:
            self._draw_row(canvas, self._head, y)
            y += self._row_height(self._head)
            canvas.rule(0, y - 0.6 * _PT, self._width, _SOFT)
        else:
            canvas.rule(0, y, self._width)
        for row, height in zip(self._rows, self._heights):
            self._draw_row(canvas, row, y)
            y += height
            canvas.rule(0, y - 0.6 * _PT, self._width)
        if self._note:
            canvas.text(self._note, 0, y + 4 * _PT)

    def _draw_row(self, canvas: _Canvas, row: list[_Text], y: float) -> None:
        first = max(text.ascent for text in row)  # letters of two scripts stand on one line
        for (x, _width), text in zip(self._columns, row):
            canvas.text(text, x, y + self.pad + first - text.ascent)


def _table(table: Table, width: float) -> _Rows:
    size, between = _Rows.size, 9 * _PT
    rows = [["" if cell is None else cell if isinstance(cell, str) else str(cell) for cell in row] for row in table.rows]
    columns = list(zip(*rows)) if rows else [() for _head in table.headers]
    room = width - between * (len(columns) - 1)
    most = [
        max([_natural_width(head, size, bold=True), *(_natural_width(cell, size) for cell in cells)])
        for head, cells in zip(table.headers, columns)
    ]
    least = [
        max(_natural_width(word, size, bold=True) for text in (head, *cells) for word in re.split(r"[ \n]", text))
        for head, cells in zip(table.headers, columns)
    ]
    widths = _shared_out(room, least, most)
    places, x = [], 0.0
    for column in widths:
        places.append((x, column))
        x += column + between
    # Numbers stand below each other at the end of their column.
    aligned = [_END if index and _is_numeric(cells) else _START for index, cells in enumerate(columns)]
    head = [
        _Text(text, size, column, bold=True, color=_SOFT, align=side)
        for text, column, side in zip(table.headers, widths, aligned)
    ]
    body = [
        [_Text(cell, size, column, align=side) for cell, column, side in zip(row, widths, aligned)]
        for row in rows
    ]
    return _Rows(table.title, places, width, body, head=head, note=table.note)


def _is_numeric(cells: Iterable[str]) -> bool:
    texts = [cell for cell in cells if cell and cell != "\u2014"]
    number = re.compile(r"<?%?[+\-\u2212]?\d[\d.,]*(\u00d710[^\d\s]+)?([ \u00a0]?[^\d\s,]+)?")
    return bool(texts) and all(number.fullmatch(text) for text in texts)


def _shared_out(room: float, least: list[float], most: list[float]) -> list[float]:
    """Widths of the columns: their longest text if there is room, never less than a word."""
    spare = room - sum(most)
    if spare >= 0:
        return [width + spare / len(most) for width in most]
    if sum(least) >= room:
        return [width * room / sum(least) for width in least]
    wanted = [big - small for small, big in zip(least, most)]
    share = (room - sum(least)) / sum(wanted)
    return [small + share * more for small, more in zip(least, wanted)]


def _facts(facts: Facts, width: float) -> _Rows:
    size = _Rows.size
    rows = [(str(name), str(value)) for name, value, *_rest in facts.rows]
    half = (width - _GAP) / 2
    name_width = max(_natural_width(name, size) for name, _value in rows) + 1 * _PT
    value_width = max(_natural_width(value, size) for _name, value in rows)
    # Long texts get the whole width; two columns of short ones save half the height.
    pairs = 2 if len(rows) > 1 and min(name_width, 0.55 * half) + value_width + 10 * _PT <= 1.25 * half else 1
    block = half if pairs == 2 else width
    name_width = min(name_width, 0.55 * block)
    places = []
    for index in range(pairs):
        left = index * (half + _GAP)
        places += [(left, name_width), (left + name_width + 10 * _PT, block - name_width - 10 * _PT)]
    texts = [
        [_Text(name, size, name_width, color=_SOFT), _Text(value, size, block - name_width - 10 * _PT)]
        for name, value in rows
    ]
    lines = [[cell for pair in texts[start:start + pairs] for cell in pair] for start in range(0, len(texts), pairs)]
    return _Rows(facts.title, places, width, lines)


# ---- Pages ----


def _pieces(report: Report, width: float) -> Iterator[_Piece]:
    yield _Title(report, width)
    cards = list(report.cards)
    for start in range(0, len(cards), 4):
        yield _Cards(cards[start:start + 4], width)
    for index, warning in enumerate(report.warnings):
        title = "" if index else tr("Warnings") if len(report.warnings) > 1 else tr("Warning")
        yield _Warning(warning, width, title=title, last=index == len(report.warnings) - 1)
    for section in report.sections:
        blocks = [block for block in section.blocks if not isinstance(block, (Facts, Table)) or block.rows]
        if not blocks:
            continue
        yield _Heading(section.title, width)
        figures: list[Figure] = []
        for block in blocks:
            if isinstance(block, Figure):
                figures.append(block)
                continue
            yield from _figure_rows(figures, width)
            figures = []
            if isinstance(block, Legend):
                yield _Legend(block, width)
            else:
                yield _table(block, width) if isinstance(block, Table) else _facts(block, width)
        yield from _figure_rows(figures, width)


def _figure_rows(figures: Sequence[Figure], width: float) -> Iterator[_Figures]:
    """Two figures share a row. With an odd number the first, the most important one, is large."""
    first = len(figures) % 2
    if first:
        yield _Figures(figures[:1], width)
    for start in range(first, len(figures), 2):
        yield _Figures(figures[start:start + 2], width)


def _pages(pieces: Iterable[_Piece], height: float) -> list[list[tuple[float, _Piece]]]:
    """Pages of pieces with their distance from the top. The first page has no header."""
    pages: list[list[tuple[float, _Piece]]] = [[]]
    waiting = deque(pieces)
    used = 0.0
    while waiting:
        piece = waiting.popleft()
        page = height if len(pages) == 1 else height - _HEADER
        top = used + (piece.space if pages[-1] else 0.0)
        room = page - top
        placed, rest = piece.fit(room, page)
        if placed is not None and _with_next(piece, waiting) > room and pages[-1]:
            placed, rest = None, piece
        if placed is None and not pages[-1]:
            placed, rest = piece, None  # taller than a page
        if placed is not None:
            pages[-1].append((top, placed))
            used = top + placed.height
        if rest is not None:
            waiting.appendleft(rest)
            pages.append([])
            used = 0.0
    return pages


def _with_next(piece: _Piece, waiting: Sequence[_Piece]) -> float:
    """The height that must stay on one page with a heading or a legend."""
    if not piece.keep or not waiting:
        return 0.0
    height = piece.height
    for following in waiting:
        height += following.space
        if not following.keep:
            return height + following.least
        height += following.height
    return height


def _draw_edges(canvas: _Canvas, report: Report, number: int, count: int, height: float) -> None:
    """Header and footer of a page."""
    half = canvas.width / 2
    if number > 1:
        canvas.text(_Text(report.title, 7.5, half, color=_SOFT), 0, 0)
        canvas.text(_Text(report.kind, 7.5, half, color=_SOFT, align=_END), half, 0)
        canvas.rule(0, 14 * _PT, canvas.width)
    y = height - 11 * _PT
    canvas.rule(0, y - 5 * _PT, canvas.width)
    canvas.text(_Text(f"PyLCSS {__version__}", 7.5, half, color=_SOFT), 0, y)
    canvas.text(_Text(tr("Page {number} of {count}", number=number, count=count), 7.5, half, color=_SOFT, align=_END), half, y)


def write_report(path: str | Path, report: Report) -> Path:
    """Write the report as a PDF file. Raises OSError if the file cannot be written."""
    path = Path(path)
    data = QtCore.QBuffer()
    data.open(QtCore.QIODevice.OpenModeFlag.WriteOnly)
    writer = QtGui.QPdfWriter(data)
    writer.setResolution(round(72 * _PT))
    writer.setPageSize(QtGui.QPageSize(QtGui.QPageSize.PageSizeId.A4))
    writer.setPageMargins(QtCore.QMarginsF(*[_MARGIN_MM] * 4), QtGui.QPageLayout.Unit.Millimeter)
    writer.setTitle(report.title)
    writer.setCreator(f"PyLCSS {__version__}")
    page = writer.pageLayout().paintRectPixels(writer.resolution())
    width, height = float(page.width()), float(page.height())

    pages = _pages(_pieces(report, width), height - _FOOTER)
    painter = QtGui.QPainter(writer)
    painter.setRenderHints(
        QtGui.QPainter.RenderHint.Antialiasing | QtGui.QPainter.RenderHint.LosslessImageRendering
    )
    canvas = _Canvas(painter, width)
    for index, pieces in enumerate(pages):
        if index:
            writer.newPage()
        _draw_edges(canvas, report, index + 1, len(pages), height)
        for top, piece in pieces:
            piece.draw(canvas, top + (_HEADER if index else 0.0))
    painter.end()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.data().data())
    return path
