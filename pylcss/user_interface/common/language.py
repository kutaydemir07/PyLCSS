# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The language of the program in Qt: saved choice, Qt's own texts, direction and menu."""

from __future__ import annotations

import logging
import re
import sys
from collections.abc import Iterable
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.translation import (
    current_language,
    is_right_to_left,
    LANGUAGES,
    SOURCE_LANGUAGE,
    start_language,
    tr_c,
    tr_in,
)
from pylcss.translation.shaping import has_arabic

__all__ = [
    "KeptDelegate",
    "add_languages",
    "apply_language",
    "interface_fonts",
    "listed",
    "mirrored",
    "open_below",
    "saved_language",
    "start_saved_language",
]

logger = logging.getLogger(__name__)

_SETTING = "ui/language"
# Fonts that come after the usual one. Without them Windows may draw Chinese text with
# Japanese letter forms.
_FONTS = {
    "ar": ("Segoe UI", "Noto Sans Arabic"),
    "zh_CN": ("Microsoft YaHei UI", "Microsoft YaHei", "Noto Sans CJK SC"),
    "ja": ("Yu Gothic UI", "Yu Gothic", "Meiryo UI", "Noto Sans CJK JP"),
    "ko": ("Malgun Gothic", "Noto Sans CJK KR"),
}


def _settings() -> QtCore.QSettings:
    return QtCore.QSettings("PyLCSS", "PyLCSS")


def saved_language() -> str:
    code = str(_settings().value(_SETTING, SOURCE_LANGUAGE))
    return code if code in LANGUAGES else SOURCE_LANGUAGE


def start_saved_language() -> str:
    """Use the saved language. Call it before the modules of the interface are loaded."""
    return start_language(saved_language())


def interface_fonts() -> tuple[str, ...]:
    """Font families that the current language needs besides the usual ones."""
    return _FONTS.get(current_language(), ())


def apply_language(app: QtWidgets.QApplication) -> None:
    """Set up Qt for the current language."""
    # Numbers have a decimal point in every language, as in solver files and formulas.
    # With the system's locale "5.000" could mean five or five thousand.
    QtCore.QLocale.setDefault(QtCore.QLocale(QtCore.QLocale.C))
    app.setLayoutDirection(QtCore.Qt.RightToLeft if is_right_to_left() else QtCore.Qt.LeftToRight)
    if is_right_to_left():
        app.installEventFilter(_Mirroring(app))
    code = current_language()
    if code == SOURCE_LANGUAGE:
        return
    # The texts of Qt itself, such as the buttons of a question.
    translator = QtCore.QTranslator(app)
    folder = QtCore.QLibraryInfo.path(QtCore.QLibraryInfo.TranslationsPath)
    if translator.load(f"qtbase_{code}", folder):
        app.installTranslator(translator)
    else:
        logger.warning("Qt has no texts for %s in %s", code, folder)


def listed(parts: Iterable[str]) -> str:
    """Translated phrases in a row, with the comma of the language."""
    return _in_a_row(parts, tr_c("list", ", "))


def dotted(*parts: str | None) -> str:
    """Translated phrases in a row with a dot between them, without the empty ones."""
    return _in_a_row(filter(None, parts), " · ")


def _in_a_row(parts: Iterable[str], separator: str) -> str:
    if is_right_to_left():
        # The mark makes the row run from right to left, and so does each part with Arabic words.
        return "\u200f" + separator.join(
            ("\u2067" if has_arabic(part) else "\u2068") + f"{part}\u2069" for part in parts)
    return separator.join(parts)


def sentences(parts: Iterable[str]) -> str:
    """Translated phrases as sentences, each with the full stop of the language."""
    stop = tr_c("list", ". ")
    return stop.join(parts) + stop.rstrip()


def start_side() -> str:
    """The side where a line begins, for the style of a page."""
    return "right" if is_right_to_left() else "left"


def margins(start: int, top: int, end: int, bottom: int) -> QtCore.QMargins:
    """Margins from the side where the text begins. Qt mirrors a layout, but not its margins."""
    return QtCore.QMargins(end, top, start, bottom) if is_right_to_left() else QtCore.QMargins(start, top, end, bottom)


def mirrored(widget: QtWidgets.QWidget, rect: QtCore.QRect) -> QtCore.QRect:
    """Where *rect* lies in *widget*, whose layout runs from right to left in Arabic."""
    return QtWidgets.QStyle.visualRect(widget.layoutDirection(), widget.rect(), rect)


def draw_line(painter: QtGui.QPainter, rect, text: str) -> None:
    """Draw one line of text from the side where the lines of the interface begin."""
    direction = QtWidgets.QApplication.layoutDirection()
    side = QtWidgets.QStyle.visualAlignment(direction, QtCore.Qt.AlignLeft)
    painter.save()
    # A name or a path in Latin letters keeps its own order.
    painter.setLayoutDirection(direction if has_arabic(text) else QtCore.Qt.LeftToRight)
    painter.drawText(rect, int(side | QtCore.Qt.AlignVCenter), text)
    painter.restore()


_ROW = re.compile(r"(<tr\b[^>]*>)(.*?)(</tr>)", re.DOTALL)
_CELL = re.compile(r"(<t[dh]\b[^>]*>)(.*?)(</t[dh]>)", re.DOTALL)
_CODE = re.compile(r"<code>.*?</code>|<kbd>[^<]*</kbd>(?:\+<kbd>[^<]*</kbd>)*", re.DOTALL)
_PADDING = re.compile(r"(padding:\s*\S+) (\S+) (\S+) ([^\s;'\"]+)")


def in_reading_direction(page: str) -> str:
    """HTML for a text browser, which mirrors the lines of a text but not the columns of a table."""
    if not is_right_to_left():
        return page

    def kept(text: str) -> str:
        return text if has_arabic(text) else f"\u2066{text}\u2069"  # "0 \u2264 x \u2264 5" keeps its order

    def row_from_right(row: re.Match) -> str:
        cells = [_PADDING.sub(r"\1 \4 \3 \2", cell[1]) + kept(cell[2]) + cell[3] for cell in _CELL.finditer(row[2])]
        return row[1] + "".join(reversed(cells)) + row[3]

    page = _ROW.sub(row_from_right, page)
    page = _CODE.sub(lambda code: kept(code[0]), page)  # the marks stay outside, so that a copied command works
    page = page.replace("<table", '<table align="right"').replace("<pre>", '<pre dir="ltr">')
    if "<body>" in page:
        return page.replace("<body>", '<body dir="rtl">')
    return f'<div dir="rtl">{page}</div>'


def open_below(menu: QtWidgets.QMenu, widget: QtWidgets.QWidget, gap: int = 0) -> None:
    """Open *menu* under *widget*, from the side where its text begins."""
    corner = QtCore.QPoint(0, widget.height() + gap)
    if widget.isRightToLeft():
        corner.setX(widget.width() - menu.sizeHint().width())
    menu.popup(widget.mapToGlobal(corner))


class KeptDelegate(QtWidgets.QStyledItemDelegate):
    """Keeps "-0.5 MPa" in one piece in a table that runs from right to left."""

    def initStyleOption(self, option, index) -> None:  # noqa: N802 - Qt API
        super().initStyleOption(option, index)
        from_right = option.direction == QtCore.Qt.RightToLeft
        if from_right and option.text and not has_arabic(option.text):
            option.text = f"\u2066{option.text}\u2069"


def _absolute(label: QtWidgets.QLabel) -> QtCore.Qt.AlignmentFlag:
    """The alignment by the direction of the label. Qt goes by the first letter of the text."""
    return QtWidgets.QStyle.visualAlignment(label.layoutDirection(), label.alignment())


class _Mirroring(QtCore.QObject):
    """In a language from right to left, leaves plots, code and numbers as they are.

    A label with an English name or a number alone starts on the right like the others.
    """

    _KEPT = (
        QtWidgets.QGraphicsView, QtWidgets.QGraphicsWidget, QtWidgets.QPlainTextEdit, QtWidgets.QAbstractSpinBox
    )

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt API
        if event.type() == QtCore.QEvent.Polish:
            if isinstance(watched, self._KEPT):
                watched.setLayoutDirection(QtCore.Qt.LeftToRight)
            elif isinstance(watched, QtWidgets.QLabel):
                watched.setAlignment(_absolute(watched))
                if watched.wordWrap() and watched.contentsMargins().isNull():
                    # Qt draws the space at the end of a wrapped line too, which moves the line to the left.
                    watched.setContentsMargins(watched.fontMetrics().horizontalAdvance(" ") + 1, 0, 0, 0)
            elif isinstance(watched, QtWidgets.QAbstractItemView):
                if type(watched.itemDelegate()) is QtWidgets.QStyledItemDelegate:
                    watched.setItemDelegate(KeptDelegate(watched))
        return False


def add_languages(menu: QtWidgets.QMenu, window: QtWidgets.QWidget) -> None:
    """Fill *menu* with the languages, each by its own name."""
    group = QtGui.QActionGroup(menu)
    chosen = saved_language()
    for code, name in LANGUAGES.items():
        action = menu.addAction(name)
        action.setCheckable(True)
        action.setChecked(code == chosen)
        action.setData(code)
        group.addAction(action)
        action.triggered.connect(lambda _checked=False, code=code: _choose(window, code))
    # A choice that waits for the next start shows as well.
    menu.aboutToShow.connect(lambda: _show_saved(group))


def _show_saved(group: QtGui.QActionGroup) -> None:
    chosen = saved_language()
    for action in group.actions():
        action.setChecked(action.data() == chosen)


def _choose(window: QtWidgets.QWidget, code: str) -> None:
    if code == saved_language():
        return
    _settings().setValue(_SETTING, code)
    if code == current_language():
        return
    # In the new language, because someone may be leaving one that they cannot read.
    box = QtWidgets.QMessageBox(window)
    box.setWindowTitle("PyLCSS")
    box.setIcon(QtWidgets.QMessageBox.Question)
    box.setLayoutDirection(QtCore.Qt.RightToLeft if is_right_to_left(code) else QtCore.Qt.LeftToRight)
    box.setText(tr_in(code, "PyLCSS changes the language when it starts again."))
    now = box.addButton(tr_in(code, "Restart now"), QtWidgets.QMessageBox.AcceptRole)
    box.addButton(tr_in(code, "Later"), QtWidgets.QMessageBox.RejectRole)
    box.setDefaultButton(now)
    box.exec()
    if box.clickedButton() is now:
        restart(window)


def restart(window: QtWidgets.QWidget) -> None:
    """Close the program, which asks about unsaved work, and open it again with the same project."""
    top = window.window()
    if not top.close():
        return
    path = getattr(getattr(top, "project", None), "path", None)  # it may just have got its first name
    arguments = ["-m", "pylcss.main"]
    if path is not None and Path(path).exists():
        arguments.append(str(path))
    started = QtCore.QProcess.startDetached(
        sys.executable, arguments, str(Path(__file__).resolve().parents[3])
    )
    if not (started[0] if isinstance(started, tuple) else started):
        logger.error("PyLCSS could not be started again")


