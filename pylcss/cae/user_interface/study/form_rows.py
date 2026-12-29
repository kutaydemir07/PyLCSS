# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The rows and sections of a form, and a dialog of such rows."""

from __future__ import annotations

import re

from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.cae.user_interface.number_input import unit_of_label
from pylcss.translation import tr_message
from pylcss.user_interface.shell import set_icon

from .entries import entries_confirmed

# Open or closed state of each section title while the application runs: pages are rebuilt
# whenever another item is selected, and a section the user opened should stay open.
_SECTION_EXPANDED: dict[str, bool] = {}

_WIDEST_LABEL = 144
_WORD = re.compile(r"[^\s\-\u3000-\u9fff]+")  # Chinese and Japanese lines break after any sign


class SectionPanel(QtWidgets.QWidget):
    """A titled part of an editor page. Clicking the full-width header opens or closes it.

    Put the content into :attr:`body_layout`. Every section of the editor column uses
    this one header, so open and closed sections look alike.
    """

    toggled = QtCore.Signal(bool)

    def __init__(self, title: str, *, collapsed: bool = False,
                 parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("SectionPanel")
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.header = QtWidgets.QPushButton()
        self.header.setObjectName("SectionHeader")
        self.header.setCheckable(True)
        self.header.setCursor(QtCore.Qt.PointingHandCursor)
        self.header.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        self.header.setIconSize(QtCore.QSize(10, 10))
        self.body = QtWidgets.QWidget()
        self.body.setObjectName("SectionBody")
        self.body_layout = QtWidgets.QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(0, 2, 0, 12)
        self.body_layout.setSpacing(6)
        outer.addWidget(self.header)
        outer.addWidget(self.body)
        self._title = ""
        self.setTitle(title)
        expanded = _SECTION_EXPANDED.get(title, not collapsed)
        self.header.setChecked(expanded)
        self._show(expanded)
        self.header.toggled.connect(self._toggled)

    def title(self) -> str:
        return self._title

    def setTitle(self, title: str) -> None:  # noqa: N802 - Qt naming, as QGroupBox
        self._title = str(title)
        self.header.setText(self._title.replace("&", "&&"))

    def is_expanded(self) -> bool:
        return self.header.isChecked()

    def set_expanded(self, expanded: bool) -> None:
        self.header.setChecked(bool(expanded))

    def _toggled(self, expanded: bool) -> None:
        _SECTION_EXPANDED[self._title] = bool(expanded)
        self._show(expanded)
        self.toggled.emit(bool(expanded))

    def _show(self, expanded: bool) -> None:
        self.body.setVisible(bool(expanded))
        set_icon(self.header, "ph.caret-down" if expanded else "ph.caret-right")


def is_switched_off(widget: QtWidgets.QWidget) -> bool:
    """Hidden by the program, and not only because the window does not show it yet."""
    return widget.isHidden() and widget.testAttribute(QtCore.Qt.WA_WState_ExplicitShowHide)


def align_label_columns(host: QtWidgets.QWidget) -> None:
    """Give all forms in *host* one label column, wide enough for the longest word of a label."""
    grids = host.findChildren(FieldGrid)
    unused = {grid for panel in host.findChildren(SectionPanel) if is_switched_off(panel)
              for grid in panel.findChildren(FieldGrid)}
    word = max((grid.longest_word() for grid in grids if grid not in unused), default=0)
    for grid in grids:
        grid.set_label_width(word)


class FieldGrid(QtWidgets.QWidget):
    """Rows of a label and its editor.

    Labels take three eighths of the width and wrap onto more lines; only a long word
    makes their column wider, so a long label never squeezes its editor. Check boxes and
    tables span the whole row.
    """

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.grid = QtWidgets.QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setHorizontalSpacing(10)
        self.grid.setVerticalSpacing(6)
        self.grid.setColumnStretch(0, 3)
        self.grid.setColumnStretch(1, 5)
        self._next = 0
        self._labels: dict[int, QtWidgets.QWidget] = {}
        self._beside_editor: list[QtWidgets.QLabel] = []

    def longest_word(self) -> int:
        """Width of the longest word of a label beside its editor. Labels hidden by a rule do not count."""
        return max((label.fontMetrics().horizontalAdvance(word) for label in self._beside_editor
                    if not is_switched_off(label) for word in _WORD.findall(label.text())), default=0)

    def set_label_width(self, word: int) -> None:
        """Make the label column at least as wide as a *word* of this width."""
        self.grid.setColumnMinimumWidth(0, min(word + 2, _WIDEST_LABEL))

    def add_row(self, label: QtWidgets.QWidget | str | None, editor: QtWidgets.QWidget,
                *, wide: bool = False) -> QtWidgets.QLabel | None:
        """Add *editor* with *label*; without a label (a check box) or when *wide*, it spans the row."""
        if isinstance(label, str):
            label = QtWidgets.QLabel(label)
        if isinstance(label, QtWidgets.QLabel):
            label.setWordWrap(True)
            # The column stretch, not the text length, sets the label width, but a word is not cut.
            label.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
            if not wide:
                self._beside_editor.append(label)
                self.set_label_width(self.longest_word())
        editor.setSizePolicy(QtWidgets.QSizePolicy.Ignored, editor.sizePolicy().verticalPolicy())
        if label is not None and wide:
            self.grid.addWidget(label, self._next, 0, 1, 2)
            self._next += 1
            self.grid.addWidget(editor, self._next, 0, 1, 2)
        elif label is not None:
            self.grid.addWidget(label, self._next, 0, QtCore.Qt.AlignVCenter)
            self.grid.addWidget(editor, self._next, 1)
        else:
            self.grid.addWidget(editor, self._next, 0, 1, 2)
        self._next += 1
        if label is not None:
            self._labels[id(editor)] = label
        entry = getattr(editor, "edit", editor)
        if hasattr(entry, "notice_changed"):
            if not entry.entry_unit and isinstance(label, QtWidgets.QLabel):
                entry.entry_unit = unit_of_label(label.text())
                label.setText(label.text().replace("/", "/\u2060"))  # no new line inside a unit such as kg/m³
            self._add_notice_row(entry)
        return label

    def _add_notice_row(self, entry: QtWidgets.QWidget) -> None:
        """A line under the editor that says why an entry was refused or changed."""
        note = QtWidgets.QLabel()
        note.setWordWrap(True)
        note.setObjectName("EntryNotice")
        note.hide()
        entry.setProperty("entryNoticeLabel", True)

        def show(message: str) -> None:
            note.setText(tr_message(message))
            note.setVisible(bool(message))

        entry.notice_changed.connect(show)
        self.grid.addWidget(note, self._next, 0, 1, 2)
        self._next += 1

    def add_wide(self, item: QtWidgets.QWidget | QtWidgets.QLayout) -> None:
        if isinstance(item, QtWidgets.QLayout):
            host = QtWidgets.QWidget()
            item.setContentsMargins(0, 0, 0, 0)
            host.setLayout(item)
            item = host
        self.grid.addWidget(item, self._next, 0, 1, 2)
        self._next += 1

    def label_for(self, editor: QtWidgets.QWidget) -> QtWidgets.QWidget | None:
        """The label of *editor*'s row, as QFormLayout.labelForField."""
        return self._labels.get(id(editor))


class EntryDialog(QtWidgets.QDialog):
    """A dialog of form rows (see :attr:`rows`) with OK and Cancel."""

    def __init__(self, title: str, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(420)
        layout = QtWidgets.QVBoxLayout(self)
        self.rows = FieldGrid()
        layout.addWidget(self.rows)
        self.buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
        )
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)

    def showEvent(self, event: QtGui.QShowEvent) -> None:  # noqa: N802 - Qt API
        """Start in the first field and reach the buttons, which are older than the rows, after the last one."""
        last = self.previousInFocusChain()
        for button in self.buttons.buttons():
            if last is not button:
                self.setTabOrder(last, button)
            last = button
        if self.focusWidget() is None or self.buttons.isAncestorOf(self.focusWidget()):
            first = next((field for field in self.rows.findChildren(QtWidgets.QWidget)
                          if field.focusPolicy() & QtCore.Qt.FocusPolicy.TabFocus and field.isEnabled()), None)
            if first is not None:
                first.setFocus(QtCore.Qt.FocusReason.TabFocusReason)
        super().showEvent(event)

    def accept(self) -> None:
        if entries_confirmed(self):
            super().accept()
