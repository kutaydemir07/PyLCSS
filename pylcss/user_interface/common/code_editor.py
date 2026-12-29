# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""A text editor for Python: line numbers, colors, indenting, completion, find and replace."""

from __future__ import annotations

import keyword
import re
from collections.abc import Sequence

from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.translation import tr
from pylcss.user_interface.common.theme_manager import COLORS, current_theme

__all__ = ["CodeEditor", "FindBar", "PythonHighlighter"]

INDENT = "    "
_GUTTER_MARGIN = 8  # on each side of the line numbers
_COMPLETE_AFTER = 2  # letters
_WORD = re.compile(r"[^\W\d]\w*")
_CODE_COLORS = {  # those that the theme has no role for
    "light": {"keyword": "#6d5f8c", "string": "#756448"},
    "dark": {"keyword": "#b9a7e6", "string": "#d9c08a"},
}


class PythonHighlighter(QtGui.QSyntaxHighlighter):
    """Colors keywords, the given variables, strings and comments."""

    _KEYWORDS = re.compile(r"\b(?:" + "|".join(keyword.kwlist) + r")\b")
    _STRINGS = re.compile(r"""(["'])(?:\\.|(?!\1).)*\1""")
    _COMMENT = re.compile(r"""#.*""")

    def __init__(self, document: QtGui.QTextDocument, variables: Sequence[str] = ()) -> None:
        super().__init__(document)
        self.keyword_format = QtGui.QTextCharFormat()
        self.variable_format = QtGui.QTextCharFormat()
        self.string_format = QtGui.QTextCharFormat()
        self.comment_format = QtGui.QTextCharFormat()
        self.keyword_format.setFontWeight(QtGui.QFont.Bold)
        self.variable_format.setFontWeight(QtGui.QFont.Bold)
        self._variables: re.Pattern[str] | None = None
        self.set_variables(variables)
        self.show_theme()

    def set_variables(self, names: Sequence[str]) -> None:
        self._variables = re.compile(r"\b(?:" + "|".join(map(re.escape, names)) + r")\b") if names else None

    def show_theme(self) -> None:
        """Choose colors that are readable on the background of the active theme."""
        colors = {**COLORS, **_CODE_COLORS[current_theme()]}
        for style, role in ((self.keyword_format, "keyword"), (self.variable_format, "success"),
                            (self.string_format, "string"), (self.comment_format, "text_dim")):
            style.setForeground(QtGui.QColor(colors[role]))
        self.rehighlight()

    def highlightBlock(self, text: str) -> None:  # noqa: N802 - Qt API
        strings = [match.span() for match in self._STRINGS.finditer(text)]
        comment = next((match.start() for match in re.finditer("#", text)
                        if not any(start < match.start() < end for start, end in strings)), len(text))
        for pattern, style in ((self._KEYWORDS, self.keyword_format), (self._variables, self.variable_format)):
            for match in pattern.finditer(text) if pattern else ():
                self.setFormat(match.start(), match.end() - match.start(), style)
        for start, end in strings:
            self.setFormat(start, end - start, self.string_format)
        self.setFormat(comment, len(text) - comment, self.comment_format)


class CodeEditor(QtWidgets.QPlainTextEdit):
    """Edits Python; ``variables`` are the names that get a color and are completed."""

    HIGHLIGHTER = PythonHighlighter

    def __init__(self, variables: Sequence[str] = ()) -> None:
        super().__init__()
        self._variables = list(variables)
        self.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
        self.highlighter = self.HIGHLIGHTER(self.document(), self._variables)
        self.line_number_area = _LineNumberArea(self)
        self._completer = QtWidgets.QCompleter(self)
        self._completer.setWidget(self)
        self._completer.setModel(QtCore.QStringListModel(self))
        self._completer.setCaseSensitivity(QtCore.Qt.CaseInsensitive)
        self._completer.activated.connect(self._insert_completion)
        self.setObjectName("CodeField")
        self.ensurePolished()
        self.setTabStopDistance(self.fontMetrics().horizontalAdvance(" ") * len(INDENT))
        self.blockCountChanged.connect(self._reserve_line_numbers)
        self.updateRequest.connect(self._scroll_line_numbers)
        self._reserve_line_numbers()

    def update_variables(self, variables: Sequence[str]) -> None:
        """Set the names that get their own color and are completed."""
        self._variables = list(variables)
        self.highlighter.set_variables(self._variables)
        self.highlighter.rehighlight()

    def changeEvent(self, event: QtCore.QEvent) -> None:  # noqa: N802 - Qt API
        super().changeEvent(event)
        if event.type() in (QtCore.QEvent.PaletteChange, QtCore.QEvent.ApplicationPaletteChange) and hasattr(
            self, "line_number_area"
        ):
            self.highlighter.show_theme()
            self.line_number_area.update()

    # -- line numbers ------------------------------------------------------------
    def line_number_width(self) -> int:
        digits = len(str(max(1, self.blockCount())))
        return self.fontMetrics().horizontalAdvance("9") * digits + 2 * _GUTTER_MARGIN

    def _reserve_line_numbers(self) -> None:
        self.setViewportMargins(self.line_number_width(), 0, 0, 0)

    def _scroll_line_numbers(self, rect: QtCore.QRect, dy: int) -> None:
        if dy:
            self.line_number_area.scroll(0, dy)
        else:
            self.line_number_area.update(0, rect.y(), self.line_number_area.width(), rect.height())
        if rect.contains(self.viewport().rect()):
            self._reserve_line_numbers()

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        area = self.contentsRect()
        self.line_number_area.setGeometry(area.left(), area.top(), self.line_number_width(), area.height())

    def paint_line_numbers(self, event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self.line_number_area)
        colors = COLORS
        painter.fillRect(event.rect(), QtGui.QColor(colors["bg_panel"]))
        painter.setFont(self.font())
        painter.setPen(QtGui.QColor(colors["text_dim"]))
        block = self.firstVisibleBlock()
        top = self.blockBoundingGeometry(block).translated(self.contentOffset()).top()
        while block.isValid() and top <= event.rect().bottom():
            painter.drawText(QtCore.QRectF(0, top, self.line_number_area.width() - _GUTTER_MARGIN,
                                           self.fontMetrics().height()),
                             int(QtCore.Qt.AlignRight), str(block.blockNumber() + 1))
            top += self.blockBoundingRect(block).height()
            block = block.next()

    # -- keys --------------------------------------------------------------------
    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:  # noqa: N802 - Qt API
        key, modifiers = event.key(), event.modifiers() & ~QtCore.Qt.KeypadModifier
        enter = key in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter)
        if self._completer.popup().isVisible() and (enter or key in (QtCore.Qt.Key_Escape, QtCore.Qt.Key_Tab)):
            event.ignore()  # the list of names takes it
        elif modifiers == QtCore.Qt.ControlModifier and key == QtCore.Qt.Key_Space:
            self._complete(at_once=True)
        elif modifiers & QtCore.Qt.ControlModifier and key == QtCore.Qt.Key_Slash:
            self._toggle_comment()
        elif modifiers & ~QtCore.Qt.ShiftModifier:
            super().keyPressEvent(event)
        elif key == QtCore.Qt.Key_Backtab:
            self._shift_lines(outwards=True)
        elif key == QtCore.Qt.Key_Tab:
            if self.textCursor().hasSelection():
                self._shift_lines(outwards=False)
            else:
                column = self.textCursor().positionInBlock()
                self.insertPlainText(" " * (len(INDENT) - column % len(INDENT)))
        elif enter:
            cursor = self.textCursor()
            typed = cursor.block().text()[: cursor.positionInBlock()]
            deeper = INDENT if self.opens_block(typed) else ""
            self.insertPlainText("\n" + re.match(r"\s*", typed)[0] + deeper)
            self.ensureCursorVisible()
        elif key == QtCore.Qt.Key_Backspace and self._delete_indent():
            pass
        else:
            super().keyPressEvent(event)
            if event.text().isalnum() or event.text() == "_" or key == QtCore.Qt.Key_Backspace:
                self._complete()
            else:
                self._completer.popup().hide()

    def _delete_indent(self) -> bool:
        """Go back by one step if there are only spaces before the cursor."""
        cursor = self.textCursor()
        column = cursor.positionInBlock()
        if cursor.hasSelection() or not column or cursor.block().text()[:column].strip(" "):
            return False
        cursor.movePosition(QtGui.QTextCursor.Left, QtGui.QTextCursor.KeepAnchor,
                            (column - 1) % len(INDENT) + 1)
        cursor.removeSelectedText()
        return True

    def opens_block(self, line: str) -> bool:
        """Whether the line after this one is indented further."""
        return line.split("#")[0].rstrip().endswith(":")

    def _selected_lines(self) -> list[QtGui.QTextBlock]:
        cursor, document = self.textCursor(), self.document()
        block = document.findBlock(cursor.selectionStart())
        last = document.findBlock(max(cursor.selectionStart(), cursor.selectionEnd() - 1)).blockNumber()
        return [document.findBlockByNumber(number) for number in range(block.blockNumber(), last + 1)]

    def _change_lines(self, change) -> None:
        """Replace the start of every selected line: ``change`` returns the old and the new start."""
        lines = self._selected_lines()
        edit = QtGui.QTextCursor(lines[0])
        edit.beginEditBlock()
        for block in lines:
            old, new = change(block.text())
            edit.setPosition(block.position())
            edit.setPosition(block.position() + len(old), QtGui.QTextCursor.KeepAnchor)
            edit.insertText(new)
        edit.endEditBlock()

    def _shift_lines(self, *, outwards: bool) -> None:
        """Indent the selected lines by one step, or take one step away."""
        if outwards:
            self._change_lines(lambda text: (re.match(r" {0,4}|\t", text)[0], ""))
        else:
            self._change_lines(lambda text: ("", INDENT if text.strip() else ""))

    def _toggle_comment(self) -> None:
        """Turn the selected lines into comments, or back."""
        texts = [block.text() for block in self._selected_lines() if block.text().strip()]
        if not texts:
            return
        if all(text.lstrip().startswith("#") for text in texts):
            def change(text: str) -> tuple[str, str]:
                found = re.match(r"(\s*)# ?", text)
                return (found[0], found[1]) if found else ("", "")
        else:
            column = min(len(text) - len(text.lstrip()) for text in texts)

            def change(text: str) -> tuple[str, str]:
                return (text[:column], text[:column] + "# ") if text.strip() else ("", "")
        self._change_lines(change)

    # -- completion --------------------------------------------------------------
    def _complete(self, *, at_once: bool = False) -> None:
        """Offer the names that begin like the word at the cursor."""
        cursor = self.textCursor()
        before = cursor.block().text()[: cursor.positionInBlock()]
        start = re.search(r"\w*$", before)[0]
        popup = self._completer.popup()
        names = sorted(name for name in self.known_words(before) if name != start and name.lower().startswith(start.lower()))
        in_text = "#" in before or before[: len(before) - len(start)].endswith(".")
        if not names or in_text or (not at_once and len(start) < _COMPLETE_AFTER):
            popup.hide()
            return
        self._completer.model().setStringList(names)
        self._completer.setCompletionPrefix(start)
        popup.setCurrentIndex(self._completer.completionModel().index(0, 0))
        rect = self.cursorRect()
        rect.translate(self.line_number_width(), 0)
        rect.setWidth(popup.sizeHintForColumn(0) + 32)
        self._completer.complete(rect)

    def known_words(self, before: str) -> set[str]:
        """What may be completed behind the text ``before`` of a line."""
        return {*self._variables, *(word for word in _WORD.findall(self.toPlainText()) if len(word) > 3)}

    def _insert_completion(self, name: str) -> None:
        cursor = self.textCursor()
        cursor.movePosition(QtGui.QTextCursor.Left, QtGui.QTextCursor.KeepAnchor,
                            len(self._completer.completionPrefix()))
        cursor.insertText(name)
        self.setTextCursor(cursor)

    # -- find --------------------------------------------------------------------
    def find_next(self, text: str, *, backwards: bool = False) -> bool:
        """Select the next place of a text, from the other end if there is none ahead."""
        flags = QtGui.QTextDocument.FindCaseSensitively
        if backwards:
            flags |= QtGui.QTextDocument.FindBackward
        if self.find(text, flags):
            return True
        start = self.textCursor()
        self.moveCursor(QtGui.QTextCursor.End if backwards else QtGui.QTextCursor.Start)
        if self.find(text, flags):
            return True
        self.setTextCursor(start)
        return False

    def replace_all(self, text: str, new: str) -> int:
        """Replace every place of a text, as one step to undo; returns how many there were."""
        places, count = QtGui.QTextCursor(self.document()), 0
        edit = QtGui.QTextCursor(self.document())
        edit.beginEditBlock()
        while text and not (places := self.document().find(
            text, places, QtGui.QTextDocument.FindCaseSensitively)).isNull():
            places.insertText(new)
            count += 1
        edit.endEditBlock()
        return count


class _LineNumberArea(QtWidgets.QWidget):
    def __init__(self, editor: CodeEditor) -> None:
        super().__init__(editor)
        self._editor = editor

    def sizeHint(self) -> QtCore.QSize:  # noqa: N802 - Qt API
        return QtCore.QSize(self._editor.line_number_width(), 0)

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:  # noqa: N802 - Qt API
        self._editor.paint_line_numbers(event)


class FindBar(QtWidgets.QWidget):
    """Find and replace in one row below an editor; Ctrl+F opens it and Esc closes it."""

    def __init__(self, editor: CodeEditor) -> None:
        super().__init__()
        self._editor = editor
        self._text, self._new = QtWidgets.QLineEdit(), QtWidgets.QLineEdit()
        self._found = QtWidgets.QLabel()
        self._found.setObjectName("FieldHint")
        row = QtWidgets.QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        for field, name in ((self._text, tr("Find")), (self._new, tr("Replace with"))):
            field.setPlaceholderText(name)
            field.setAccessibleName(name)
            row.addWidget(field, 1)
            if field is self._text:
                for symbol, tip, backwards in (("\u2191", tr("Previous"), True), ("\u2193", tr("Next"), False)):
                    row.addWidget(self._button(symbol, lambda backwards=backwards: self._find(backwards), tip))
        row.addWidget(self._button(tr("Replace"), self._replace))
        row.addWidget(self._button(tr("Replace all"), self._replace_all))
        row.addWidget(self._found)
        self._text.textChanged.connect(self._found.clear)
        self._text.returnPressed.connect(lambda: self._find(False))
        self._new.returnPressed.connect(self._replace)
        self._shortcut(QtGui.QKeySequence.Find, editor, self.open)
        self._shortcut(QtCore.Qt.Key_Escape, self, self.close_bar)
        self.hide()

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:  # noqa: N802 - Qt API
        """Return in a field must not press the default button of the window."""
        if event.key() not in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
            super().keyPressEvent(event)

    def _button(self, text: str, slot, tip: str = "") -> QtWidgets.QPushButton:
        button = QtWidgets.QPushButton(text)
        button.setAutoDefault(False)
        button.setToolTip(tip)
        button.clicked.connect(lambda _checked=False: slot())
        return button

    @staticmethod
    def _shortcut(keys, parent: QtWidgets.QWidget, slot) -> None:
        shortcut = QtGui.QShortcut(QtGui.QKeySequence(keys), parent, slot)
        shortcut.setContext(QtCore.Qt.WidgetWithChildrenShortcut)

    def open(self) -> None:
        """Show the row and look for what is selected."""
        selected = self._editor.textCursor().selectedText()
        if selected and "\u2029" not in selected:
            self._text.setText(selected)
        self.show()
        self._text.setFocus()
        self._text.selectAll()

    def close_bar(self) -> None:
        self.hide()
        self._editor.setFocus()

    def _find(self, backwards: bool) -> None:
        if self._text.text():
            found = self._editor.find_next(self._text.text(), backwards=backwards)
            self._found.setText("" if found else tr("Not found"))

    def _replace(self) -> None:
        cursor = self._editor.textCursor()
        if self._text.text() and cursor.selectedText() == self._text.text():
            cursor.insertText(self._new.text())
        self._find(False)

    def _replace_all(self) -> None:
        count = self._editor.replace_all(self._text.text(), self._new.text())
        self._found.setText(tr("{count} replaced", count=count) if count else tr("Not found"))
