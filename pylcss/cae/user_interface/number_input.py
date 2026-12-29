# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""Reading typed numbers, and telling the user when an entry was not taken as typed.

Every numeric entry of the CAE windows reads numbers with :func:`parse_decimal`. Qt's own
readers drop a decimal comma as a thousands separator: "2,5" became 25 in a C-locale field,
and "2.5" became 25 in a spin box on a comma-decimal system.
"""

from __future__ import annotations

import math
import re

from PySide6 import QtCore, QtGui, QtWidgets

from pylcss.translation import tr, tr_message
from pylcss.user_interface.common.theme_manager import set_look

__all__ = [
    "DecimalSpinBox",
    "IntegerSpinBox",
    "NumberFormatError",
    "announce",
    "clear_entry_notice",
    "comma_note",
    "entry_notice",
    "format_number",
    "parse_decimal",
    "parse_number_list",
    "range_text",
    "show_entry_notice",
    "unit_of_label",
]

_NUMBER = re.compile(r"([+-]?(?:\d+(?:[.,]\d*)?|[.,]\d+)(?:[eE][+-]?\d+)?)\s*(.*)", re.DOTALL)
_THOUSANDS_LOOK = re.compile(r"[+-]?[1-9]\d{0,2},\d{3}")
_UNIT_SYMBOLS = frozenset(
    ("mm", "cm", "m", "N", "kN", "MPa", "GPa", "Pa", "t", "kg", "g", "s", "ms", "Hz", "rpm", "K", "C", "°C",
     "°", "deg", "rad", "%", "J", "mJ", "kJ", "W", "mW")
)


class NumberFormatError(ValueError):
    """A typed number cannot be read; the message tells the user what to write."""


def _plain_unit(unit: str) -> str:
    """One spelling per unit, so that N/mm2, N/mm^2 and N/mm² are the same."""
    text = str(unit or "")
    for old, new in (("²", "2"), ("³", "3"), ("⁴", "4"), ("^", ""), ("·", ""), ("*", ""),
                     ("μ", "µ"), ("deg", "°"), (" ", "")):
        text = text.replace(old, new)
    return "MPa" if text == "N/mm2" else text


def unit_of_label(label: str) -> str:
    """The unit a field label states in its last brackets: "Pressure (MPa)" gives "MPa"."""
    match = re.search(r"\(([^()]*)\)\s*$", str(label or ""))
    unit = match.group(1).strip() if match else ""
    # Other remarks stand in brackets too: "(relative)", "(0=normal only)".
    symbols = [re.sub(r"[0-9²³⁴^]+$", "", part) for part in re.split(r"[/·*\s]+", unit.removeprefix("1/"))]
    return unit if unit and all(symbol in _UNIT_SYMBOLS for symbol in symbols) else ""


def format_number(value) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value if value is not None else "")
    if not math.isfinite(number):
        return str(number)
    if number == int(number) and abs(number) < 1e15:
        return f"{int(number)}"
    return f"{number:.6g}"


def parse_decimal(text: str, unit: str = "") -> float:
    """The number written in *text*; a comma and a point are both decimal separators.

    The field's own *unit* may follow the number. Everything that could be read in two
    ways (1.234,5 or 1,234.5) and every other unit raises :class:`NumberFormatError`.
    """
    raw = str(text or "").strip()
    if not raw:
        raise NumberFormatError("Enter a number.")
    match = _NUMBER.fullmatch(raw.replace("−", "-").replace("\u00a0", " "))
    if match is None:
        raise NumberFormatError(f"“{raw}” is not a number.")
    number, rest = match.groups()
    if rest[:1] in {".", ",", "'", "’"} or rest[:1].isdigit():
        raise NumberFormatError(
            f"“{raw}” can be read in more than one way. Write it without thousands separators, "
            "for example 1234.5 or 1234,5."
        )
    if rest and _plain_unit(rest) != _plain_unit(unit):
        raise NumberFormatError(
            f"“{raw}”: this field is in {unit}. Convert the value and enter it in {unit}."
            if unit else f"“{raw}”: enter the number without “{rest}”."
        )
    value = float(number.replace(",", "."))
    if not math.isfinite(value):
        raise NumberFormatError(f"“{raw}” is too large.")
    return value


def comma_note(text: str, value: float) -> str:
    """A remark for "1,234", which some users write for one thousand."""
    number = _NUMBER.match(str(text or "").strip())
    if number and _THOUSANDS_LOOK.fullmatch(number.group(1)):
        return tr("“{group}” was read as {value}: a comma is a decimal separator.",
                  group=number.group(1), value=format_number(value))
    return ""


def parse_number_list(text: str, count: int | None = None) -> list[float]:
    """Numbers separated by commas, semicolons, tabs or spaces.

    A comma inside a number ("0,5; 1,5" or "0,5 1,5") is a decimal comma when another
    separator splits the numbers. With *count*, a different number of values is an error.
    """
    raw = str(text or "").strip()
    ambiguous = NumberFormatError(
        tr("“{raw}”: the commas can be decimal commas or separators. Write decimal points, "
        "or separate the numbers with semicolons.", raw=raw)
    )
    if ";" in raw or "\t" in raw:
        fields = [field.strip() for field in re.split(r"[;\t]", raw)]
    else:
        fields = raw.split()
        inner = [bool(re.search(r"\d,\d", field)) for field in fields]
        ending = [field.endswith(",") or field.startswith(",") for field in fields]
        if any(inner) and len(fields) > 1:
            if any(ending):
                raise ambiguous
        else:
            fields = raw.split(",") if "," in raw else fields
            fields = [part for field in fields for part in field.split()]
    while fields and not fields[-1]:
        fields.pop()
    values = [parse_decimal(field) for field in fields]
    if count is not None and len(values) != count:
        if len(values) == 2 * count and "." not in raw and "," in raw:
            raise ambiguous
        raise NumberFormatError(f"“{raw}”: {count} numbers are needed, {len(values)} found.")
    return values


# ---------------------------------------------------------------------------
# Notices
# ---------------------------------------------------------------------------
def entry_notice(editor: QtWidgets.QWidget) -> str:
    """The message shown for the last entry of *editor*, or an empty text."""
    return str(editor.property("entryNotice") or "")


def show_entry_notice(editor: QtWidgets.QWidget, message: str) -> None:
    """Say at the field and in the status bar why an entry was changed or refused.

    The field keeps a yellow frame, with the message as its tooltip, until the next edit.
    A form row also shows the message under the field (see FieldGrid).
    """
    if not entry_notice(editor):
        editor.setProperty("entryNoticeToolTip", editor.toolTip())
    editor.setProperty("entryNotice", message)
    editor.setProperty("entryNoticeSeen", False)
    editor.setToolTip(tr_message(message))
    set_look(editor, noticed=True)
    editor.notice_changed.emit(message)
    announce(editor, message, popup=not editor.property("entryNoticeLabel"))


def announce(editor: QtWidgets.QWidget, message: str, *, popup: bool = True) -> None:
    """Show *message* below *editor* and in the status bar of its window."""
    if popup and editor.isVisible():
        # Later, because the change of the focus that ended the entry also closes tooltips.
        QtCore.QTimer.singleShot(0, editor, lambda: QtWidgets.QToolTip.showText(
            editor.mapToGlobal(QtCore.QPoint(0, editor.height())), message, editor))
    window = editor.parentWidget()
    while window is not None:
        if isinstance(window, QtWidgets.QMainWindow):
            window.statusBar().showMessage(tr_message(message), 15000)
            break
        window = window.parentWidget()


def clear_entry_notice(editor: QtWidgets.QWidget) -> None:
    if not entry_notice(editor):
        return
    editor.setProperty("entryNotice", "")
    editor.setToolTip(str(editor.property("entryNoticeToolTip") or ""))
    set_look(editor, noticed=False)
    editor.notice_changed.emit("")


def range_text(minimum: float | None, maximum: float | None, unit: str = "") -> str:
    suffix = f" {unit}" if unit else ""
    if minimum is not None and maximum is not None:
        return tr("between {minimum} and {maximum}{suffix}",
                  minimum=format_number(minimum), maximum=format_number(maximum), suffix=suffix)
    if minimum is not None:
        return tr("{minimum}{suffix} or more", minimum=format_number(minimum), suffix=suffix)
    return tr("{maximum}{suffix} or less", maximum=format_number(maximum), suffix=suffix)


# ---------------------------------------------------------------------------
# Spin boxes
# ---------------------------------------------------------------------------
class _SpinEntry:
    """Reads typed text with :func:`parse_decimal` and reports what it could not take."""

    entry_unit = ""

    def _setup_entry(self) -> None:
        self.setLocale(QtCore.QLocale(QtCore.QLocale.Language.C))
        self.setKeyboardTracking(False)
        self.lineEdit().textEdited.connect(lambda _text: clear_entry_notice(self))

    def _unit(self) -> str:
        return self.suffix().strip() or self.entry_unit

    def _typed(self, text: str) -> str:
        return text.removeprefix(self.prefix()).removesuffix(self.suffix()).strip()

    def _read(self, text: str) -> float:
        if self.specialValueText() and text.strip() == self.specialValueText():
            return self.minimum()
        return parse_decimal(self._typed(text), self._unit())

    def stepBy(self, steps: int) -> None:  # noqa: N802 - Qt API
        clear_entry_notice(self)
        super().stepBy(steps)

    def validate(self, text: str, position: int):
        state = QtGui.QValidator.State
        try:
            number = self._read(text)
        except NumberFormatError:
            return state.Intermediate, text, position
        inside = self.minimum() <= number <= self.maximum()
        return (state.Acceptable if inside else state.Intermediate), text, position

    def fixup(self, text: str) -> str:
        """Qt asks for a valid text once, when an entry it cannot take is committed."""
        try:
            number = self._read(text)
        except NumberFormatError as exc:
            show_entry_notice(self, tr("{exc} {value} was kept.",
                                       exc=tr_message(exc), value=format_number(self.value())))
            return self.textFromValue(self.value())
        limit = min(max(number, self.minimum()), self.maximum())
        show_entry_notice(
            self, tr("{number} is not allowed: enter "
                  "{range_text}. {limit} was set.",
                     number=format_number(number), range_text=range_text(self.minimum(), self.maximum(), self._unit()), limit=format_number(limit)))
        return self.textFromValue(limit)


class DecimalSpinBox(_SpinEntry, QtWidgets.QDoubleSpinBox):
    notice_changed = QtCore.Signal(str)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._setup_entry()

    def valueFromText(self, text: str) -> float:  # noqa: N802 - Qt API
        try:
            number = self._read(text)
        except NumberFormatError:
            return self.value()
        kept = round(number, self.decimals())
        if not entry_notice(self):
            if abs(kept - number) > 1e-9 * max(1.0, abs(number)) or (number and not kept):
                show_entry_notice(self, tr("{number} was rounded to {kept}: "
                                        "this field keeps {decimals} decimals.",
                                           number=format_number(number), kept=format_number(kept), decimals=self.decimals()))
            elif note := comma_note(self._typed(text), number):
                show_entry_notice(self, note)
        return kept


class IntegerSpinBox(_SpinEntry, QtWidgets.QSpinBox):
    notice_changed = QtCore.Signal(str)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._setup_entry()

    def _read(self, text: str) -> int:
        typed = self._typed(text)
        if self.isGroupSeparatorShown() and re.fullmatch(r"[+-]?\d{1,3}(,\d{3})+", typed):
            # The box writes its own value like this.
            return int(typed.replace(",", ""))
        number = super()._read(text)
        # "1,234" in a field of whole numbers is one thousand to some users.
        if number != int(number) or _THOUSANDS_LOOK.fullmatch(typed):
            raise NumberFormatError(f"“{typed}”: enter a whole number without separators.")
        return int(number)

    def valueFromText(self, text: str) -> int:  # noqa: N802 - Qt API
        try:
            return self._read(text)
        except NumberFormatError:
            return self.value()


class TrimmedDoubleSpinBox(DecimalSpinBox):
    """A spin box that shows 7.5 mm rather than 7.5000 mm.

    The decimals still set the precision a value is kept and stepped at;
    only the trailing zeros are left out of the text.
    """

    def textFromValue(self, value: float) -> str:  # noqa: N802 - Qt naming
        # Adding zero turns a rounded -0.0 into 0.0.
        text = f"{round(value, self.decimals()) + 0.0:.{self.decimals()}f}"
        if "." in text:
            text = text.rstrip("0").rstrip(".")
        return text
