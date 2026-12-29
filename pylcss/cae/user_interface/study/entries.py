# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.
"""The entries of a form: each has set_value() and says with committed what the user entered."""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.cae.user_interface.cad.boundary_visuals import format_force
from pylcss.cae.user_interface.number_input import (
    IntegerSpinBox,
    NumberFormatError,
    clear_entry_notice,
    comma_note,
    entry_notice,
    format_number,
    parse_decimal,
    parse_number_list,
    range_text,
    show_entry_notice,
)
from pylcss.translation import tr, tr_message
from pylcss.user_interface.common.choices import shown_value


class NumberEdit(QtWidgets.QLineEdit):
    """Decimal entry that accepts scientific notation and commits on Enter/focus-out.

    A spin box rounds 7.85e-9 t/mm^3 to zero. A comma and a point are both read as the
    decimal separator. An entry that is refused or limited to the allowed range is
    reported at the field (see show_entry_notice); it never changes the value unnoticed.
    """

    committed = QtCore.Signal(float)
    notice_changed = QtCore.Signal(str)

    def __init__(self, value: Any = 0.0, *, minimum: float | None = None,
                 maximum: float | None = None, special_zero: str | None = None,
                 scale: float = 1.0, unit: str = "", parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._minimum = minimum
        self._maximum = maximum
        self._special_zero = special_zero
        # The unit that may be typed after the number; a form row takes it from its label.
        self.entry_unit = unit
        # The field shows and accepts value × scale (a display unit such as
        # kg/m³); value() and committed keep the setting's own unit.
        self._scale = float(scale)
        if special_zero:
            self.setPlaceholderText(special_zero)
        self._value = 0.0
        self.set_value(value)
        self.textEdited.connect(lambda _text: clear_entry_notice(self))
        self.editingFinished.connect(self.commit)

    def value(self) -> float:
        return self._value

    def _shown_text(self) -> str:
        if self._value != self._value:
            return "?"
        if self._special_zero and self._value == 0.0:
            return ""
        return format_number(self._value * self._scale)

    def set_value(self, value: Any) -> None:
        try:
            self._value = float(value)
        except (TypeError, ValueError):
            # Unreadable in the project file: the field shows "?" and the setting
            # stays invalid until a number is entered.
            self._value = float("nan")
        self.setText(self._shown_text())

    def commit(self) -> str:
        """Take the typed number; return the notice when it was refused or changed."""
        text = self.text().strip()
        if text == self._shown_text():
            # Not edited: the shown digits may be fewer than those of the value.
            return ""
        notice = ""
        if not text and self._special_zero:
            number = 0.0
        else:
            try:
                typed = parse_decimal(text, self.entry_unit)
            except NumberFormatError as exc:
                notice = tr("{exc} {special_zero} was kept.",
                            exc=tr_message(exc), special_zero=self._shown_text() or self._special_zero)
                self.set_value(self._value)
                show_entry_notice(self, notice)
                return notice
            number = typed / self._scale
            low, high = self._minimum, self._maximum
            limited = number if low is None else max(float(low), number)
            limited = limited if high is None else min(float(high), limited)
            if limited != number:
                allowed = range_text(None if low is None else low * self._scale,
                                     None if high is None else high * self._scale, self.entry_unit)
                notice = (tr("{typed} is not allowed: enter {allowed}. "
                          "{limited} was set.",
                             typed=format_number(typed), allowed=allowed, limited=format_number(limited * self._scale)))
                number = limited
            else:
                notice = comma_note(text, typed)
        changed = number != self._value
        self.set_value(number)
        if notice:
            show_entry_notice(self, notice)
        if changed:
            self.committed.emit(number)
        return notice


class NumberListEdit(QtWidgets.QLineEdit):
    """Several numbers in one text setting: "0.5, 0.02", or rows such as "0, 0; 100, 0.001".

    The entry is stored with decimal points, one comma between numbers and one semicolon
    between rows, as the study reads it. A text that can be read in two ways is refused.
    """

    committed = QtCore.Signal(str)
    notice_changed = QtCore.Signal(str)
    entry_unit = ""

    def __init__(self, value: Any = "", *, rows: bool = False,
                 parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(str(value if value is not None else ""), parent)
        self._rows = rows
        self._text = self.text()
        self.textEdited.connect(lambda _text: clear_entry_notice(self))
        self.editingFinished.connect(self.commit)

    def set_value(self, value: Any) -> None:
        self._text = str(value if value is not None else "")
        self.setText(self._text)

    def _normalized(self, text: str) -> str:
        rows = [row for row in text.replace("\n", ";").split(";") if row.strip()] if self._rows else [text]
        return "; ".join(
            ", ".join(f"{number:.12g}" for number in parse_number_list(row)) for row in rows if row.strip()
        )

    def commit(self) -> str:
        """Take the typed numbers; return the notice when they were refused."""
        text = self.text().strip()
        if text == self._text:
            return ""
        try:
            normalized = self._normalized(text)
        except NumberFormatError as exc:
            notice = tr("{exc} The previous numbers were kept.", exc=tr_message(exc))
            self.setText(self._text)
            show_entry_notice(self, notice)
            return notice
        changed = normalized != self._text
        self.set_value(normalized)
        if changed:
            self.committed.emit(normalized)
        return ""


class RestatedNumberEdit(QtWidgets.QWidget):
    """A number field with the value in another unit beside it."""

    committed = QtCore.Signal(float)

    def __init__(self, value: Any, restate: Callable[[float], str], *,
                 minimum: float | None = None, maximum: float | None = None,
                 parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._restate = restate
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self.edit = NumberEdit(value, minimum=minimum, maximum=maximum)
        self.hint = QtWidgets.QLabel()
        self.hint.setObjectName("FieldHint")
        self.hint.setMinimumWidth(72)
        layout.addWidget(self.edit, 1)
        layout.addWidget(self.hint)
        self.edit.committed.connect(self._committed)
        self._show_hint()

    def set_value(self, value: Any) -> None:
        self.edit.set_value(value)
        self._show_hint()

    def setToolTip(self, text: str) -> None:  # noqa: N802 - Qt naming
        self.edit.setToolTip(text)

    def _committed(self, number: float) -> None:
        self._show_hint()
        self.committed.emit(number)

    def _show_hint(self) -> None:
        text = self._restate(self.edit.value())
        self.hint.setText(f"= {text}" if text else "")


def large_force(value: float) -> str:
    """A force of at least 1 kN with its prefix; a smaller one would only repeat the field."""
    return ("−" if value < 0.0 else "") + format_force(value) if abs(value) >= 1e3 else ""


def speed_in_km_h(value: float) -> str:
    """A speed in m/s (= mm/ms) restated in km/h, as test speeds are quoted."""
    return f"{value * 3.6:.4g} km/h".replace("-", "−") if value else ""


class TextEdit(QtWidgets.QLineEdit):
    """One line of text."""

    committed = QtCore.Signal(str)

    def __init__(self, value: Any, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.set_value(value)
        self.editingFinished.connect(lambda: self.committed.emit(self.text()))

    def set_value(self, value: Any) -> None:
        self.setText("" if value is None else str(value))


class CheckEntry(QtWidgets.QCheckBox):
    committed = QtCore.Signal(bool)

    def __init__(self, label: str, value: Any, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(label, parent)
        self.set_value(value)
        self.toggled.connect(self.committed)

    def set_value(self, value: Any) -> None:
        self.setChecked(bool(value))


class IntegerEntry(IntegerSpinBox):
    committed = QtCore.Signal(int)

    def __init__(self, value: Any, *, minimum: float | None = None, maximum: float | None = None,
                 special_zero: str | None = None, suffix: str = "",
                 parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setSuffix(suffix)
        self.setRange(0 if minimum is None else int(minimum), 1_000_000_000 if maximum is None else int(maximum))
        if special_zero:
            self.setSpecialValueText(special_zero)
        self.set_value(value)
        self.valueChanged.connect(self.committed)

    def set_value(self, value: Any) -> None:
        try:
            self.setValue(int(value or 0))
        except (TypeError, ValueError):
            self.setValue(self.minimum())


class ChoiceEntry(QtWidgets.QComboBox):
    """A list of stored values, each shown under its readable name."""

    committed = QtCore.Signal(object)

    def __init__(self, items: Sequence[str], value: Any, labels: Mapping[str, str] | None = None,
                 parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        items = [str(item) for item in items]
        if value is not None and str(value) not in items:
            items.append(str(value))
        for item in items:
            self.addItem(tr((labels or {}).get(item) or shown_value(item)), item)
        self.set_value(value)
        self.currentIndexChanged.connect(lambda index: self.committed.emit(self.itemData(index)))

    def set_value(self, value: Any) -> None:
        """Show *value*. One that the list does not offer (Picked among the rules) changes nothing."""
        index = self.findData(str(value))
        if index >= 0:
            self.setCurrentIndex(index)


class PathEdit(QtWidgets.QWidget):
    """Path field with a Browse button for a file or a folder."""

    committed = QtCore.Signal(str)

    def __init__(self, value: str, *, folder: bool = False, file_filter: str = "All files (*)",
                 base_dir: Callable[[], str | None] | None = None, placeholder: str | None = None,
                 parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._folder = folder
        self._filter = file_filter
        self._base_dir = base_dir
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self.edit = QtWidgets.QLineEdit(str(value or ""))
        self.edit.setPlaceholderText(placeholder or "")
        self.edit.editingFinished.connect(lambda: self.committed.emit(self.edit.text().strip()))
        browse = QtWidgets.QToolButton()
        browse.setText("…")
        browse.setToolTip(tr("Browse"))
        browse.clicked.connect(self._browse)
        layout.addWidget(self.edit, 1)
        layout.addWidget(browse)

    def set_value(self, value: Any) -> None:
        self.edit.setText(str(value or ""))

    def _browse(self) -> None:
        start = self.edit.text().strip() or (self._base_dir() if self._base_dir else "") or ""
        if self._folder:
            path = QtWidgets.QFileDialog.getExistingDirectory(self, tr("Select folder"), start)
        else:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, tr("Select file"), start, self._filter)
        if path:
            self.edit.setText(path)
            self.committed.emit(path)


class TextBlockEdit(QtWidgets.QPlainTextEdit):
    """Multi-line text, as high as its lines, committed when the field loses focus."""

    committed = QtCore.Signal(str)

    def __init__(self, value: str, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setTabChangesFocus(True)
        self.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Fixed)
        self.blockCountChanged.connect(self.updateGeometry)
        self.set_value(value)

    def set_value(self, value: Any) -> None:
        self._text = str(value or "")
        if self.toPlainText() != self._text:
            self.setPlainText(self._text)

    def commit(self) -> str:
        text = self.toPlainText()
        if text != self._text:
            self._text = text
            self.committed.emit(text)
        return ""

    def sizeHint(self) -> QtCore.QSize:  # noqa: N802 - Qt API
        lines = min(max(self.blockCount() + 1, 3), 12)
        return QtCore.QSize(super().sizeHint().width(), lines * self.fontMetrics().lineSpacing() + 12)

    def focusOutEvent(self, event: QtGui.QFocusEvent) -> None:
        super().focusOutEvent(event)
        self.commit()


def flush_pending_edits(root: QtWidgets.QWidget) -> str:
    """Commit the entry under *root* that has the focus, before a shortcut such as F5 or Ctrl+S runs.

    Returns the notice when the entry was refused or changed, so that a run can wait for
    the user to look at it.
    """
    focused = QtWidgets.QApplication.focusWidget()
    if focused is None or focused is not root and not root.isAncestorOf(focused):
        return ""
    if isinstance(focused, (NumberEdit, NumberListEdit, TextBlockEdit)):
        return focused.commit()
    if isinstance(focused, QtWidgets.QLineEdit):
        focused.editingFinished.emit()
    elif isinstance(focused, QtWidgets.QAbstractSpinBox):
        before = entry_notice(focused)
        focused.interpretText()
        notice = entry_notice(focused)
        return notice if notice != before else ""
    return ""


def entries_confirmed(root: QtWidgets.QWidget) -> bool:
    """False when a number under *root* was refused or changed and the user was not yet told.

    OK of a dialog commits the focused field. Closing it in the same click would hide what
    happened to that entry, so the first click only shows the notice.
    """
    flush_pending_edits(root)
    editors = [editor for kind in (QtWidgets.QLineEdit, QtWidgets.QAbstractSpinBox)
               for editor in root.findChildren(kind)
               if entry_notice(editor) and not editor.property("entryNoticeSeen")]
    for editor in editors:
        editor.setProperty("entryNoticeSeen", True)
    return not editors
