# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The text view of the model page: one system written as text.

What is typed becomes blocks a moment later, and a change of the blocks changes only
the lines it concerns.  While a line cannot be read, the blocks stay as they were.
"""

from __future__ import annotations

from collections.abc import Callable
from html import escape
import re
from typing import Any

from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.mdao.system_modeling.system_description import FUNCTION, describe, described_nodes
from pylcss.mdao.system_modeling.text_names import DECLARATION, KEYWORDS, kind_of
from pylcss.mdao.system_modeling.text_parser import ParsedText, Problem, parse_text
from pylcss.mdao.system_modeling.text_writer import revise_text
from pylcss.mdao.system_modeling.types import SystemRecord
from pylcss.translation import tr, tr_message, tr_n
from pylcss.user_interface.common.code_editor import CodeEditor, PythonHighlighter
from pylcss.user_interface.common.theme_manager import COLORS
from pylcss.user_interface.common.ui_kit import Notice

from .text_sync import BlockWriter

__all__ = ["TextView"]

_TYPING_PAUSE = 400  # ms until typed text becomes blocks
_UNFINISHED_PAUSE = 1500  # ms until a line that is being typed counts as an error
_LISTED_PROBLEMS = 4
_EXAMPLE = """\
design variable width [mm]: 10 to 50
design variable force [N]: 0 to 2000

function Bending(width, force) -> stress, mass:
    stress = 6 * force * 300 / width**3
    mass = 2.4e-3 * width**2

quantity of interest stress [MPa]: <= 250
quantity of interest mass [kg]: minimize
"""


class _SystemHighlighter(PythonHighlighter):
    """Colors the declarations; the indented code of the functions is Python."""

    _RULES = (
        (re.compile(f"^{DECLARATION.pattern}", re.IGNORECASE), "keyword_format"),
        (re.compile(r"(?<=\s)to(?=\s)|\bminimize\b|\bmaximize\b", re.IGNORECASE), "keyword_format"),
        (re.compile(r"\[[^\]]*\]"), "variable_format"),
        (re.compile(r'"(?:[^"\\]|\\.)*"'), "string_format"),
        (re.compile(r'(?<=#).*|#'), "comment_format"),
    )

    def highlightBlock(self, text: str) -> None:  # noqa: N802 - Qt API
        if text[:1].isspace():
            super().highlightBlock(text)
            return
        for pattern, style in self._RULES:
            for match in pattern.finditer(text):
                self.setFormat(match.start(), match.end() - match.start(), getattr(self, style))


class _SystemEditor(CodeEditor):
    """The code editor for the lines that declare variables and functions."""

    HIGHLIGHTER = _SystemHighlighter

    def __init__(self) -> None:
        super().__init__()
        self.setPlaceholderText(tr("Write a system here, for example:") + "\n\n" + _EXAMPLE)
        self.setAccessibleName(tr("System as text"))
        self._problem_marks: list[QtWidgets.QTextEdit.ExtraSelection] = []
        self.cursorPositionChanged.connect(self._show_marks)
        self.textChanged.connect(self._show_marks)

    def opens_block(self, line: str) -> bool:
        return super().opens_block(line) and kind_of(line)[0] in ("", FUNCTION)

    def known_words(self, before: str) -> set[str]:
        """A line that begins at the edge starts with a keyword."""
        return set(KEYWORDS.values()) if re.fullmatch(r"\w*", before) else super().known_words(before)

    def mark_problems(self, errors: tuple[Problem, ...], hints: tuple[Problem, ...]) -> None:
        """Underline the lines that have a problem."""
        colors = COLORS
        self._problem_marks = []
        for problems, color in ((errors, "danger"), (hints, "warn_text")):
            for problem in problems:
                block = self.document().findBlockByNumber(problem.line - 1)
                mark = QtWidgets.QTextEdit.ExtraSelection()
                mark.cursor = QtGui.QTextCursor(block)
                mark.cursor.setPosition(block.position() + len(block.text()) - len(block.text().lstrip()))
                mark.cursor.movePosition(QtGui.QTextCursor.EndOfBlock, QtGui.QTextCursor.KeepAnchor)
                mark.format.setUnderlineStyle(QtGui.QTextCharFormat.WaveUnderline)
                mark.format.setUnderlineColor(QtGui.QColor(colors[color]))
                self._problem_marks.append(mark)
        self._show_marks()

    def _show_marks(self) -> None:
        """The line of the cursor stands out, because its block is the selected one."""
        if self.document().isEmpty():  # the example is shown there
            self.setExtraSelections([])
            return
        line = QtWidgets.QTextEdit.ExtraSelection()
        line.cursor = self.textCursor()
        line.cursor.clearSelection()
        line.format.setProperty(QtGui.QTextFormat.FullWidthSelection, True)
        line.format.setBackground(QtGui.QColor(COLORS["bg_input"]))
        self.setExtraSelections([line, *self._problem_marks])


class TextView(QtWidgets.QWidget):
    """An editor for the text of one system, and the list of lines to fix."""

    written = QtCore.Signal()  # the text or its problems changed
    block_chosen = QtCore.Signal(object)  # the block at the cursor, or None

    def __init__(self, start_system: Callable[[], None]) -> None:
        super().__init__()
        self._start_system = start_system  # called when text is typed before there is a system
        self._starting = False
        self._system: SystemRecord | None = None
        self._parsed: ParsedText = parse_text("")
        self._readable: str | None = None  # the last text that agreed with the blocks
        self._typed = False  # not turned into blocks yet
        self._known = ""  # what the editor held when it last reported a change
        self._replacing = False
        self._writer: BlockWriter | None = None

        self.editor = _SystemEditor()
        self.problems = Notice()
        self.problems.linkActivated.connect(self._open_link)
        self.problems.hide()
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(12, 0, 12, 0)
        layout.setSpacing(8)
        layout.addWidget(self.editor, 1)
        layout.addWidget(self.problems)

        self._pause = QtCore.QTimer(self)
        self._pause.setSingleShot(True)
        self._pause.timeout.connect(self._on_pause)
        self.editor.textChanged.connect(self._on_typed)
        self.editor.cursorPositionChanged.connect(self._on_cursor_moved)

    def show_theme(self) -> None:
        """Mark the problems in the colors of the active theme."""
        self.editor.mark_problems(self._parsed.errors, self._parsed.hints)

    # -- which system ----------------------------------------------------------
    @property
    def system(self) -> SystemRecord | None:
        return self._system

    def show_system(self, system: SystemRecord | None) -> None:
        """Show the text of a system as its blocks are now."""
        if self._starting:  # by what stands in the editor
            self._set_system(system)
            return
        if system is not self._system or system is None:
            self._set_system(system)
            self._typed, self._readable = False, None
            self._pause.stop()
            self._replacing = True
            try:
                self.editor.setPlainText(_text_of(system, "") if system is not None else "")
            finally:
                self._replacing = False
            self._parsed = parse_text(self.editor.toPlainText())
        self.follow()

    def _set_system(self, system: SystemRecord | None) -> None:
        self._system = system
        self._writer = BlockWriter(system["graph"]) if system is not None else None

    def close_system(self) -> None:
        """Forget the system without writing to it, for example because it was removed."""
        self._pause.stop()
        self._typed = False
        self._set_system(None)

    # -- text to blocks --------------------------------------------------------
    def _on_typed(self) -> None:
        # Qt also reports a change when only the colors of the text change.
        before, self._known = self._known, self.editor.toPlainText()
        if self._known != before and not self._replacing:
            self._typed = True
            self._pause.start(_TYPING_PAUSE)

    def _on_pause(self) -> None:
        line = self.editor.textCursor().blockNumber() + 1
        unfinished = any(problem.line == line for problem in parse_text(self.editor.toPlainText()).errors)
        if unfinished and self._pause.interval() == _TYPING_PAUSE:
            self._pause.start(_UNFINISHED_PAUSE - _TYPING_PAUSE)
        else:
            self.commit()

    def commit(self) -> None:
        """Turn what was typed into blocks now."""
        self._pause.stop()
        if not self._typed:
            return
        self._typed = False
        text = self.editor.toPlainText()
        if self._system is None:
            if not text.strip():
                return
            self._starting = True
            try:
                self._start_system()
            finally:
                self._starting = False
        self._system["text"] = text
        self._read(text)
        if not self._parsed.errors:
            self._writer.sort(self._parsed.system)
        self.written.emit()
        self._on_cursor_moved()

    def _read(self, text: str) -> None:
        self._parsed = parse_text(text)
        self._show_problems()
        if not self._parsed.errors and self._writer is not None:
            self._readable = text
            self._writer.write(self._parsed.system)

    def unfinished_text(self) -> str | None:
        """What was typed a moment ago and is not in the blocks yet."""
        return self.editor.toPlainText() if self._typed else None

    def has_errors(self) -> bool:
        return bool(self._parsed.errors)

    def finish_step(self) -> None:
        """What is typed after this is another step to undo on the canvas."""
        self.commit()
        if self._writer is not None:
            self._writer.finish_step()

    def forget_errors(self) -> None:
        """Go back to the last text that agreed with the blocks."""
        if self._system is not None:
            self._system.pop("text", None)
            if self._readable is not None:
                self._system["text"] = self._readable
        system = self._system
        self._set_system(None)
        self.show_system(system)

    # -- blocks to text --------------------------------------------------------
    def follow(self) -> None:
        """Bring the text in line with blocks that were changed elsewhere."""
        self.commit()
        if self._system is None:
            self._show_problems()
            return
        # Errors that nobody typed come from blocks that share a name; begin again without them.
        shown = "" if self._parsed.errors else self.editor.toPlainText()
        text = _text_of(self._system, shown)
        if text != self.editor.toPlainText():
            self._replace(text)
        self._read(text)
        if "text" in self._system and not self._parsed.errors:
            self._system["text"] = text

    def _replace(self, text: str) -> None:
        """Change only what differs, so that the cursor and the undo history stay."""
        now = self.editor.toPlainText()
        start = _common_length(now, text)
        end = _common_length(now[start:][::-1], text[start:][::-1])
        self._replacing = True
        try:
            cursor = QtGui.QTextCursor(self.editor.document())
            cursor.setPosition(_utf16_length(now[:start]))
            cursor.setPosition(_utf16_length(now[: len(now) - end]), QtGui.QTextCursor.KeepAnchor)
            cursor.insertText(text[start : len(text) - end])
        finally:
            self._replacing = False

    # -- lines and blocks ------------------------------------------------------
    def _on_cursor_moved(self) -> None:
        if not self._replacing and not self._typed:
            self.block_chosen.emit(self.block_at_cursor())

    def block_at_cursor(self) -> Any | None:
        """The block that the line of the cursor describes, if the text can be read."""
        if self._system is None or self._parsed.errors or self._typed:
            return None
        line = self.editor.textCursor().blockNumber()
        for item, span in zip(self._parsed.system.items, self._parsed.spans):
            if span.start <= line < span.end:
                return next((node for known, node in described_nodes(self._system["graph"])
                             if known.key == item.key), None)
        return None

    def go_to(self, node: Any, *, select_name: bool = False) -> None:
        """Put the cursor on the line of a block."""
        if self._system is None:
            return
        key = next((item.key for item, known in described_nodes(self._system["graph"]) if known is node), None)
        for item, span in zip(self._parsed.system.items, self._parsed.spans):
            if item.key == key:
                line = self.editor.textCursor().blockNumber()
                if select_name or not span.start <= line < span.end:
                    self._go_to_line(span.start + 1, item.name if select_name else "")
        if select_name:
            self.editor.setFocus()

    def go_to_problem(self) -> None:
        """Put the cursor on the first line that cannot be read."""
        if self._parsed.errors:
            self._go_to_line(self._parsed.errors[0].line)
            self.editor.setFocus()

    def _go_to_line(self, line: int, word: str = "") -> None:
        block = self.editor.document().findBlockByNumber(line - 1)
        cursor = QtGui.QTextCursor(block)
        place = re.search(rf"(?<!\w){re.escape(word)}(?!\w)", block.text()) if word else None
        if place:
            cursor.setPosition(block.position() + place.start())
            cursor.setPosition(block.position() + place.end(), QtGui.QTextCursor.KeepAnchor)
        self.editor.setTextCursor(cursor)
        self.editor.centerCursor()

    # -- problems --------------------------------------------------------------
    def _open_link(self, line: str) -> None:
        self._go_to_line(int(line))
        self.editor.setFocus()

    def _show_problems(self) -> None:
        problems = (*self._parsed.errors, *self._parsed.hints)
        self.editor.mark_problems(self._parsed.errors, self._parsed.hints)
        rows = [f'<a href="{problem.line}">{tr("Line {line}", line=problem.line)}</a>: {escape(tr_message(problem.message))}'
                for problem in problems[:_LISTED_PROBLEMS]]
        if len(problems) > _LISTED_PROBLEMS:
            more = len(problems) - _LISTED_PROBLEMS
            rows.append(tr_n("{count} more below", "{count} more below", more))
        self.problems.setText("<br>".join(rows))
        self.problems.setVisible(bool(rows))


def _text_of(system: SystemRecord, shown: str) -> str:
    """What the person typed, or else what is shown, brought in line with the blocks."""
    return revise_text(system.get("text", shown), describe(system["graph"]))


def _common_length(first: str, second: str) -> int:
    length = min(len(first), len(second))
    return next((index for index in range(length) if first[index] != second[index]), length)


def _utf16_length(text: str) -> int:
    """Qt counts characters outside the basic plane, such as emoji, twice."""
    return len(text.encode("utf-16-le")) // 2
